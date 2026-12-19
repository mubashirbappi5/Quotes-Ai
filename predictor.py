"""Pure-NumPy inference for the quote LSTM model.

The model (Embedding -> LSTM(128) -> Dense softmax) is read straight from
lstm_model.keras, so neither TensorFlow nor a Keras backend is needed at runtime.
"""
from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path

import h5py
import numpy as np

BASE = Path(__file__).parent


class _Tokenizer:
    """Stand-in for keras' legacy Tokenizer: just enough to unpickle and encode."""

    def __setstate__(self, state):
        self.__dict__.update(state)

    def encode(self, text: str) -> list[int]:
        if self.lower:
            text = text.lower()
        text = text.translate(str.maketrans({c: self.split for c in self.filters}))
        oov = self.word_index.get(self.oov_token)
        ids = []
        for w in text.split(self.split):
            if not w:
                continue
            i = self.word_index.get(w)
            if i is not None and (not self.num_words or i < self.num_words):
                ids.append(i)
            elif oov is not None:
                ids.append(oov)
        return ids

    def known(self, word: str) -> bool:
        return word.lower() in self.word_index


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Tokenizer":
            return _Tokenizer
        return super().find_class(module, name)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class QuotePredictor:
    def __init__(self, base: Path = BASE):
        with open(base / "tokenizer.pkl", "rb") as f:
            self.tok: _Tokenizer = _Unpickler(f).load()
        with open(base / "max_len.pkl", "rb") as f:
            self.max_len = int(pickle.load(f))

        z = zipfile.ZipFile(base / "lstm_model.keras")
        cfg = json.loads(z.read("config.json"))
        self.input_len = cfg["config"]["layers"][0]["config"]["batch_shape"][1]
        with h5py.File(io.BytesIO(z.read("model.weights.h5")), "r") as w:
            L = w["layers"]
            self.emb = L["embedding/vars/0"][()]
            self.Wx = L["lstm/cell/vars/0"][()]
            self.Wh = L["lstm/cell/vars/1"][()]
            self.b = L["lstm/cell/vars/2"][()]
            self.Wd = L["dense/vars/0"][()]
            self.bd = L["dense/vars/1"][()]
        self.units = self.Wh.shape[0]
        self.index_word = {i: w for w, i in self.tok.word_index.items()}
        self.oov_id = self.tok.word_index.get(self.tok.oov_token)
        self._valid = np.zeros(self.Wd.shape[1], np.float32)
        self._valid[[i for i in self.index_word if i < len(self._valid)]] = 1.0
        if self.oov_id is not None:
            self._valid[self.oov_id] = 0.0

        # Inputs are pre-padded with token 0 and the embedding has no mask, so the
        # LSTM state after k padding steps is the same for every input: cache it.
        self._pad_states = [(np.zeros(self.units, np.float32),) * 2]
        xz = self.emb[0] @ self.Wx + self.b
        h, c = self._pad_states[0]
        for _ in range(self.input_len):
            h, c = self._step(xz, h, c)
            self._pad_states.append((h, c))

    def _step(self, xz, h, c):
        z = xz + h @ self.Wh
        u = self.units
        i = _sigmoid(z[:u])
        f = _sigmoid(z[u : 2 * u])
        g = np.tanh(z[2 * u : 3 * u])
        o = _sigmoid(z[3 * u :])
        c = f * c + i * g
        h = o * np.tanh(c)
        return h, c

    def probs(self, text: str) -> np.ndarray:
        ids = self.tok.encode(text)[-self.input_len :]
        h, c = self._pad_states[self.input_len - len(ids)]
        for t in ids:
            h, c = self._step(self.emb[t] @ self.Wx + self.b, h, c)
        logits = h @ self.Wd + self.bd
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def _usable(self, p: np.ndarray) -> np.ndarray:
        p = p * self._valid
        return p / p.sum()

    def top_k(self, text: str, k: int = 8) -> list[tuple[str, float]]:
        p = self._usable(self.probs(text))
        idx = np.argsort(p)[::-1][:k]
        return [(self.index_word[i], float(p[i])) for i in idx if p[i] > 0]

    def next_word(self, text: str, temperature: float = 0.0, top_k: int = 0,
                  rng: np.random.Generator | None = None) -> tuple[str, float]:
        p = self._usable(self.probs(text))
        if temperature <= 0:
            i = int(p.argmax())
            return self.index_word[i], float(p[i])
        rng = rng or np.random.default_rng()
        logp = np.log(p + 1e-12) / temperature
        if top_k:
            cut = np.argsort(logp)[::-1][top_k:]
            logp[cut] = -np.inf
        q = np.exp(logp - logp.max())
        q /= q.sum()
        i = int(rng.choice(len(q), p=q))
        return self.index_word[i], float(p[i])
