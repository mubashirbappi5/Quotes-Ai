import time
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor import QuotePredictor

st.set_page_config(page_title="Quote AI", page_icon="✨", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;1,500&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero {
  background: linear-gradient(135deg, #6d28d9 0%, #db2777 55%, #f59e0b 100%);
  border-radius: 22px; padding: 30px 36px; color: white; margin-bottom: 22px;
  box-shadow: 0 12px 40px rgba(109, 40, 217, .25);
}
.hero h1 { font-family: 'Playfair Display', serif; font-size: 2.6rem; margin: 0; color: white; }
.hero p { margin: 6px 0 0; opacity: .92; font-size: 1.05rem; }
.quote-card {
  position: relative; background: linear-gradient(180deg, #fffdf7, #fff7ed);
  border: 1px solid #fde7c7; border-radius: 20px; padding: 44px 40px 26px;
  box-shadow: 0 10px 30px rgba(0,0,0,.06); margin: 8px 0 14px;
}
.quote-card:before {
  content: "\\201C"; position: absolute; top: -34px; left: 14px; line-height: 1;
  font-family: 'Playfair Display', serif; font-size: 7rem; color: #f59e0b; opacity: .35;
}
.quote-text {
  font-family: 'Playfair Display', serif; font-style: italic; font-size: 1.75rem;
  line-height: 1.5; color: #1f2937;
}
.seed { color: #6d28d9; font-weight: 600; font-style: normal; }
.gen  { color: #1f2937; }
.cursor { display:inline-block; width:3px; height:1.4rem; background:#db2777;
          margin-left:4px; animation: blink 1s steps(1) infinite; vertical-align: middle; }
@keyframes blink { 50% { opacity: 0; } }
.meta { margin-top: 14px; color: #92400e; font-size: .85rem; letter-spacing: .02em; }
.pill { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size:.78rem;
        background:#ede9fe; color:#5b21b6; margin-right:6px; }
.hist { border-left: 4px solid #db2777; background: rgba(219,39,119,.05);
        padding: 10px 14px; border-radius: 8px; margin-bottom: 8px;
        font-family: 'Playfair Display', serif; font-style: italic; }
.hist small { font-family: 'Inter', sans-serif; font-style: normal; color:#6b7280; }
div.stButton > button { border-radius: 999px; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return QuotePredictor()


model = load_model()

ss = st.session_state
ss.setdefault("text_input", "")
ss.setdefault("history", [])
ss.setdefault("last", None)


def set_text(t: str):
    ss.text_input = t


def append_word(w: str):
    set_text((ss.text_input.strip() + " " + w).strip())


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Generation settings")
    n_words = st.slider("Words to generate", 1, 40, 12)
    mode = st.radio(
        "Decoding",
        ["Greedy (most likely)", "Creative (sampling)"],
        help="Greedy always picks the top word. Sampling adds variety.",
    )
    temperature, top_k = 0.0, 0
    if mode.startswith("Creative"):
        temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.05,
                                help="Lower = safer, higher = wilder")
        top_k = st.slider("Top-k filter", 0, 100, 20,
                          help="Sample only from the k most likely words (0 = all)")
    animate = st.toggle("Typewriter animation", value=True)
    speed = st.slider("Animation speed (ms / word)", 30, 500, 120, disabled=not animate)
    n_suggest = st.slider("Next-word suggestions", 3, 15, 8)

    st.divider()
    st.subheader("📊 Model")
    st.markdown(
        f"""
- **Architecture:** Embedding → LSTM({model.units}) → Dense
- **Vocabulary:** {len(model.tok.word_index):,} words
- **Context length:** {model.input_len} tokens
"""
    )

# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="hero">
  <h1>✨ Quote AI</h1>
  <p>Type a word or two — the LSTM predicts the next words and completes a famous-style quote.</p>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown("##### ✍️ Start your quote")
    st.text_input(
        "Seed text",
        key="text_input",
        placeholder="e.g.  life is   ·   love   ·   the best way to",
        label_visibility="collapsed",
    )

    st.caption("Try an example:")
    examples = ["life is", "love", "the best way to", "be yourself", "happiness is",
                "i am", "never", "success"]
    st.pills("Examples", examples, key="ex_pick", label_visibility="collapsed",
             on_change=lambda: (set_text(ss.ex_pick), setattr(ss, "ex_pick", None))
             if ss.ex_pick else None)

    b1, b2, b3 = st.columns([2, 1.2, 1])
    go = b1.button("🚀 Generate quote", type="primary", use_container_width=True,
                   disabled=not ss.text_input.strip())
    b2.button("➕ Add 1 word", use_container_width=True, disabled=not ss.text_input.strip(),
              on_click=lambda: append_word(
                  model.next_word(ss.text_input, temperature, top_k)[0]))
    b3.button("🧹 Clear", use_container_width=True, on_click=set_text, args=("",))

    unknown = [w for w in ss.text_input.lower().split() if w and not model.tok.known(w.strip('.,!?;:"'))]
    if unknown:
        st.warning(f"Not in vocabulary (treated as unknown): {', '.join(unknown)}")

    card = st.empty()

    def render(seed: str, words: list[str], done: bool, confs: list[float] | None = None):
        gen = " ".join(words)
        cursor = "" if done else '<span class="cursor"></span>'
        meta = ""
        if done and confs:
            avg = float(np.mean(confs))
            meta = (f'<div class="meta"><span class="pill">{len(words)} words</span>'
                    f'<span class="pill">avg confidence {avg:.0%}</span>'
                    f'<span class="pill">{"greedy" if temperature == 0 else f"T={temperature}"}</span></div>')
        card.markdown(
            f'<div class="quote-card"><div class="quote-text"><span class="seed">{seed}</span> '
            f'<span class="gen">{gen}</span>{cursor}</div>{meta}</div>',
            unsafe_allow_html=True,
        )

    if go:
        seed = ss.text_input.strip()
        rng = np.random.default_rng()
        text, words, confs = seed, [], []
        for _ in range(n_words):
            w, p = model.next_word(text, temperature, top_k, rng)
            words.append(w)
            confs.append(p)
            text += " " + w
            if animate:
                render(seed, words, False)
                time.sleep(speed / 1000)
        render(seed, words, True, confs)
        ss.last = {"seed": seed, "words": words, "confs": confs, "t": temperature}
        ss.history.insert(0, {"quote": text, "seed": seed,
                              "time": datetime.now().strftime("%H:%M:%S")})
    elif ss.last and ss.last["seed"] == ss.text_input.strip():
        temperature = ss.last["t"]
        render(ss.last["seed"], ss.last["words"], True, ss.last["confs"])
    elif ss.text_input.strip():
        render(ss.text_input.strip(), [], False)

    if ss.last and ss.last["seed"] == ss.text_input.strip():
        full = ss.last["seed"] + " " + " ".join(ss.last["words"])
        c1, c2 = st.columns(2)
        c1.button("📝 Use as new seed", use_container_width=True, on_click=set_text, args=(full,))
        c2.download_button("⬇️ Download quote", full + "\n", file_name="quote.txt",
                           use_container_width=True)

        with st.expander("🔍 Word-by-word confidence"):
            df = pd.DataFrame({"step": range(1, len(ss.last["words"]) + 1),
                               "word": ss.last["words"], "confidence": ss.last["confs"]})
            chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("step:O", title=None, axis=alt.Axis(labelExpr="datum.value")),
                y=alt.Y("confidence:Q", axis=alt.Axis(format="%"), title="Confidence"),
                color=alt.Color("confidence:Q", scale=alt.Scale(scheme="purplered"), legend=None),
                tooltip=["word", alt.Tooltip("confidence:Q", format=".1%")],
            ).properties(height=220)
            text_layer = alt.Chart(df).mark_text(dy=-8, fontSize=11).encode(
                x="step:O", y="confidence:Q", text="word")
            st.altair_chart(chart + text_layer, use_container_width=True)

with right:
    st.markdown("##### 🔮 Next-word prediction")
    if ss.text_input.strip():
        preds = model.top_k(ss.text_input, n_suggest)
        st.caption(f"After “{ss.text_input.strip()}” the model expects… (click to add)")
        labels = {f"{w} · {p:.0%}": w for w, p in preds}
        st.pills("Suggestions", list(labels), key=f"sugg_{ss.text_input}",
                 label_visibility="collapsed",
                 on_change=lambda k=f"sugg_{ss.text_input}": append_word(labels[ss[k]])
                 if ss.get(k) else None)

        df = pd.DataFrame(preds, columns=["word", "probability"])
        bar = alt.Chart(df).mark_bar(cornerRadiusEnd=6).encode(
            y=alt.Y("word:N", sort="-x", title=None),
            x=alt.X("probability:Q", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("probability:Q", scale=alt.Scale(scheme="purplered"), legend=None),
            tooltip=["word", alt.Tooltip("probability:Q", format=".2%")],
        ).properties(height=max(160, 30 * len(preds)))
        st.altair_chart(bar, use_container_width=True)
    else:
        st.info("Type a word on the left to see live next-word predictions here.")

    st.markdown("##### 🕘 History")
    if ss.history:
        for h in ss.history[:8]:
            st.markdown(f'<div class="hist">“{h["quote"]}”<br><small>seed: <b>{h["seed"]}</b>'
                        f' · {h["time"]}</small></div>', unsafe_allow_html=True)
        hc1, hc2 = st.columns(2)
        hc1.download_button("⬇️ Export all", "\n".join(h["quote"] for h in ss.history) + "\n",
                            file_name="quotes.txt", use_container_width=True)
        if hc2.button("Clear history", use_container_width=True):
            ss.history = []
            st.rerun()
    else:
        st.caption("Generated quotes will appear here.")
