# Quote AI

An interactive **LSTM-based Quote Generator & Next-Word Predictor** built with Streamlit and pure-NumPy inference. Enter a word or phrase, and the model predicts the most likely next words and completes a quote in real time.

- **Live App:** [quotes-ai.streamlit.app](https://quotes-ai.streamlit.app/)
- **Training Notebook (Kaggle):** [mubashirbappi/quote-rnn](https://www.kaggle.com/code/mubashirbappi/quote-rnn)

---

## Features

- **Quote Generation:** Type any seed text (or pick from quick example prompts) and generate multi-word continuations with optional typewriter animation.
- **Greedy & Creative Decoding:** Switch between deterministic **Greedy** decoding and **Creative Sampling** with adjustable **Temperature** and **Top-k** filtering.
- **Live Next-Word Predictions:** Inspect the top-k predicted next words with probability bars and click any suggestion pill to append it directly.
- **Word-by-Word Confidence:** View per-step model confidence scores for each generated word.
- **History & Export:** Keep track of generated quotes in the session history and download individual quotes or export all as `.txt`.
- **Zero-TensorFlow Runtime:** [`predictor.py`](predictor.py) loads weights directly from `lstm_model.keras` and runs **pure-NumPy LSTM inference**, keeping deployment fast and lightweight without needing TensorFlow or Keras installed at runtime.

---

## Model & Architecture

- **Architecture:** `Embedding → LSTM(128) → Dense (Softmax)`
- **Inference Engine:** Custom NumPy forward pass (`QuotePredictor` in [`predictor.py`](predictor.py)) with pre-computed padding-state caching
- **Trained On:** Kaggle Notebook — [Quote RNN](https://www.kaggle.com/code/mubashirbappi/quote-rnn)

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml       # Light green-white-black theme configuration
├── app.py                # Streamlit web application & UI
├── predictor.py          # Pure-NumPy LSTM inference engine
├── lstm_model.keras      # Saved Keras model archive (used for inference)
├── lstm_model.h5         # Saved HDF5 model weights
├── tokenizer.pkl         # Fitted word tokenizer
├── max_len.pkl           # Sequence context length
├── requirements.txt      # Python dependencies
└── README.md
```

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/mubashirbappi5/Quotes-Ai.git
   cd Quotes-Ai
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```
