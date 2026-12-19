import time
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor import QuotePredictor

st.set_page_config(page_title="Quote AI", page_icon="✦", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;1,400;1,500&family=Inter:wght@400;500;600&display=swap');

:root {
  --bg: #FFFFFF;
  --surface: #FFFFFF;
  --surface-soft: #F3F8F4;
  --border: #E2E8E4;
  --border-green: #BBF7D0;
  --ink: #111827;
  --ink-muted: #374151;
  --accent: #15803D;
  --accent-hover: #166534;
  --accent-soft: #DCFCE7;
}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  background-color: var(--bg) !important;
  color: var(--ink) !important;
}

/* Force crisp black text across all Streamlit widgets & markdown */
.stApp p, .stApp span, .stApp label, .stApp li,
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
div[data-testid="stCaptionContainer"] p,
div[data-testid="stWidgetLabel"] p {
  color: var(--ink) !important;
}

div[data-testid="stCaptionContainer"] p {
  color: var(--ink-muted) !important;
}

section[data-testid="stSidebar"] {
  background-color: var(--surface-soft) !important;
  border-right: 1px solid var(--border);
  color: var(--ink) !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] li {
  color: var(--ink) !important;
}

.block-container {
  padding-top: 2.2rem;
  padding-bottom: 3rem;
  max-width: 1120px;
}

/* Minimal editorial header */
.hero {
  padding: 6px 0 20px;
  margin-bottom: 24px;
  border-bottom: 2px solid var(--accent-soft);
}
.hero-eyebrow {
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent) !important;
  margin-bottom: 6px;
}
.hero h1 {
  font-family: 'Playfair Display', Georgia, serif;
  font-weight: 600;
  font-size: 2.35rem;
  letter-spacing: -0.02em;
  margin: 0;
  color: var(--ink) !important;
}
.hero p {
  margin: 6px 0 0;
  color: var(--ink-muted) !important;
  font-size: 0.96rem;
  font-weight: 400;
}

/* Section headings */
.section-label {
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent) !important;
  margin: 4px 0 10px;
}

/* Soft green & white quote card */
.quote-card {
  position: relative;
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent);
  border-radius: 16px;
  padding: 36px 34px 24px;
  box-shadow: 0 4px 18px rgba(21, 128, 61, 0.06);
  margin: 14px 0 16px;
}
.quote-card:before {
  content: "\\201C";
  position: absolute;
  top: 8px;
  left: 22px;
  line-height: 1;
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 3.4rem;
  color: var(--accent-soft);
}
.quote-text {
  font-family: 'Playfair Display', Georgia, serif;
  font-style: italic;
  font-size: 1.6rem;
  line-height: 1.55;
  color: var(--ink) !important;
  padding-top: 8px;
}
.seed {
  color: var(--accent) !important;
  font-weight: 600;
  font-style: normal;
}
.gen {
  color: var(--ink) !important;
}
.cursor {
  display: inline-block;
  width: 2.5px;
  height: 1.3rem;
  background: var(--accent);
  margin-left: 4px;
  animation: blink 1s steps(1) infinite;
  vertical-align: middle;
}
@keyframes blink { 50% { opacity: 0; } }

.meta {
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.pill {
  display: inline-block;
  padding: 3px 11px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 500;
  background: var(--accent-soft);
  color: var(--accent-hover) !important;
  border: 1px solid var(--border-green);
}

/* History items */
.hist {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  padding: 12px 14px;
  border-radius: 10px;
  margin-bottom: 10px;
  font-family: 'Playfair Display', Georgia, serif;
  font-style: italic;
  font-size: 0.98rem;
  line-height: 1.45;
  color: var(--ink) !important;
}
.hist small {
  display: block;
  margin-top: 4px;
  font-family: 'Inter', sans-serif;
  font-style: normal;
  font-size: 0.76rem;
  color: var(--ink-muted) !important;
}

/* Inputs & buttons */
div[data-testid="stTextInput"] input {
  background-color: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 0.65rem 0.9rem !important;
  font-size: 0.96rem !important;
  color: var(--ink) !important;
}
div[data-testid="stTextInput"] input::placeholder {
  color: #6B7280 !important;
  opacity: 1 !important;
}
div[data-testid="stTextInput"] input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(21, 128, 61, 0.14) !important;
}

div.stButton > button,
div[data-testid="stDownloadButton"] > button {
  border-radius: 10px !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  border: 1px solid var(--border) !important;
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  transition: all 0.15s ease !important;
}
div.stButton > button p,
div[data-testid="stDownloadButton"] > button p {
  color: var(--ink) !important;
}
div.stButton > button:hover,
div[data-testid="stDownloadButton"] > button:hover {
  border-color: var(--accent) !important;
  background-color: var(--surface-soft) !important;
}
div.stButton > button[kind="primary"] {
  background-color: var(--accent) !important;
  color: #FFFFFF !important;
  border-color: var(--accent) !important;
}
div.stButton > button[kind="primary"] p {
  color: #FFFFFF !important;
}
div.stButton > button[kind="primary"]:hover {
  background-color: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
}
div.stButton > button:disabled {
  opacity: 0.45 !important;
}

/* Pills (example & suggestion chips) */
button[data-testid="stBaseButton-pills"] {
  background-color: var(--surface-soft) !important;
  color: var(--ink) !important;
  border: 1px solid var(--border) !important;
}
button[data-testid="stBaseButton-pills"]:hover {
  background-color: var(--accent-soft) !important;
  border-color: var(--accent) !important;
}

/* Subtle empty state */
.empty-note {
  background: var(--surface-soft);
  border: 1px dashed var(--border-green);
  border-radius: 12px;
  padding: 18px 16px;
  color: var(--ink-muted) !important;
  font-size: 0.88rem;
  text-align: center;
}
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
    st.markdown('<div class="section-label">Generation</div>', unsafe_allow_html=True)
    n_words = st.slider("Words to generate", 1, 40, 12)
    mode = st.radio(
        "Decoding",
        ["Greedy (most likely)", "Creative (sampling)"],
        help="Greedy always picks the top word. Sampling adds variety.",
    )
    temperature, top_k = 0.0, 0
    if mode.startswith("Creative"):
        temperature = st.slider(
            "Temperature",
            0.1,
            2.0,
            0.8,
            0.05,
            help="Lower = safer, higher = wilder",
        )
        top_k = st.slider(
            "Top-k filter",
            0,
            100,
            20,
            help="Sample only from the k most likely words (0 = all)",
        )
    animate = st.toggle("Typewriter animation", value=True)
    speed = st.slider("Animation speed (ms / word)", 30, 500, 120, disabled=not animate)
    n_suggest = st.slider("Next-word suggestions", 3, 15, 8)

    st.divider()
    st.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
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
  <div class="hero-eyebrow">LSTM Quote Generator</div>
  <h1>Quote AI</h1>
  <p>Enter a few words to predict what comes next and compose a quote.</p>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown('<div class="section-label">Start your quote</div>', unsafe_allow_html=True)
    st.text_input(
        "Seed text",
        key="text_input",
        placeholder="e.g. life is · love · the best way to",
        label_visibility="collapsed",
    )

    st.caption("Examples")
    examples = [
        "life is",
        "love",
        "the best way to",
        "be yourself",
        "happiness is",
        "i am",
        "never",
        "success",
    ]
    st.pills(
        "Examples",
        examples,
        key="ex_pick",
        label_visibility="collapsed",
        on_change=lambda: (set_text(ss.ex_pick), setattr(ss, "ex_pick", None))
        if ss.ex_pick
        else None,
    )

    b1, b2, b3 = st.columns([2, 1.2, 1])
    go = b1.button(
        "Generate",
        type="primary",
        use_container_width=True,
        disabled=not ss.text_input.strip(),
    )
    b2.button(
        "+1 Word",
        use_container_width=True,
        disabled=not ss.text_input.strip(),
        on_click=lambda: append_word(
            model.next_word(ss.text_input, temperature, top_k)[0]
        ),
    )
    b3.button("Clear", use_container_width=True, on_click=set_text, args=("",))

    unknown = [
        w
        for w in ss.text_input.lower().split()
        if w and not model.tok.known(w.strip('.,!?;:"'))
    ]
    if unknown:
        st.warning(f"Not in vocabulary (treated as unknown): {', '.join(unknown)}")

    card = st.empty()

    def render(seed: str, words: list[str], done: bool, confs: list[float] | None = None):
        gen = " ".join(words)
        cursor = "" if done else '<span class="cursor"></span>'
        meta = ""
        if done and confs:
            avg = float(np.mean(confs))
            mode_label = "greedy" if temperature == 0 else f"T={temperature}"
            meta = (
                f'<div class="meta">'
                f'<span class="pill">{len(words)} words</span>'
                f'<span class="pill">{avg:.0%} avg confidence</span>'
                f'<span class="pill">{mode_label}</span>'
                f"</div>"
            )
        card.markdown(
            f'<div class="quote-card"><div class="quote-text">'
            f'<span class="seed">{seed}</span> '
            f'<span class="gen">{gen}</span>{cursor}'
            f"</div>{meta}</div>",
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
        ss.history.insert(
            0,
            {
                "quote": text,
                "seed": seed,
                "time": datetime.now().strftime("%H:%M:%S"),
            },
        )
    elif ss.last and ss.last["seed"] == ss.text_input.strip():
        temperature = ss.last["t"]
        render(ss.last["seed"], ss.last["words"], True, ss.last["confs"])
    elif ss.text_input.strip():
        render(ss.text_input.strip(), [], False)

    if ss.last and ss.last["seed"] == ss.text_input.strip():
        full = ss.last["seed"] + " " + " ".join(ss.last["words"])
        c1, c2 = st.columns(2)
        c1.button(
            "Use as new seed",
            use_container_width=True,
            on_click=set_text,
            args=(full,),
        )
        c2.download_button(
            "Download quote",
            full + "\n",
            file_name="quote.txt",
            use_container_width=True,
        )

        with st.expander("Word-by-word confidence"):
            df = pd.DataFrame(
                {
                    "step": range(1, len(ss.last["words"]) + 1),
                    "word": ss.last["words"],
                    "confidence": ss.last["confs"],
                }
            )
            chart = (
                alt.Chart(df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#16A34A")
                .encode(
                    x=alt.X("step:O", title=None, axis=alt.Axis(labelExpr="datum.value", labelColor="#111827")),
                    y=alt.Y(
                        "confidence:Q",
                        axis=alt.Axis(format="%", gridColor="#E5E7EB", labelColor="#111827", titleColor="#111827"),
                        title="Confidence",
                    ),
                    tooltip=["word", alt.Tooltip("confidence:Q", format=".1%")],
                )
                .properties(height=210)
            )
            text_layer = (
                alt.Chart(df)
                .mark_text(dy=-8, fontSize=11, color="#111827")
                .encode(x="step:O", y="confidence:Q", text="word")
            )
            st.altair_chart(
                (chart + text_layer).properties(background="#FFFFFF").configure_view(strokeWidth=0),
                use_container_width=True,
            )

with right:
    st.markdown('<div class="section-label">Next-word predictions</div>', unsafe_allow_html=True)
    if ss.text_input.strip():
        preds = model.top_k(ss.text_input, n_suggest)
        st.caption(f"After “{ss.text_input.strip()}” — click a word to append")
        labels = {f"{w} · {p:.0%}": w for w, p in preds}
        st.pills(
            "Suggestions",
            list(labels),
            key=f"sugg_{ss.text_input}",
            label_visibility="collapsed",
            on_change=lambda k=f"sugg_{ss.text_input}": append_word(labels[ss[k]])
            if ss.get(k)
            else None,
        )

        df = pd.DataFrame(preds, columns=["word", "probability"])
        bar = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=5, color="#16A34A")
            .encode(
                y=alt.Y("word:N", sort="-x", title=None, axis=alt.Axis(labelColor="#111827")),
                x=alt.X(
                    "probability:Q",
                    axis=alt.Axis(format="%", gridColor="#E5E7EB", labelColor="#111827"),
                    title=None,
                ),
                tooltip=["word", alt.Tooltip("probability:Q", format=".2%")],
            )
            .properties(height=max(160, 28 * len(preds)), background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(bar, use_container_width=True)
    else:
        st.markdown(
            '<div class="empty-note">Type a word on the left to see live next-word predictions.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-label" style="margin-top: 22px;">History</div>', unsafe_allow_html=True)
    if ss.history:
        for h in ss.history[:8]:
            st.markdown(
                f'<div class="hist">“{h["quote"]}”'
                f'<small>seed: <b>{h["seed"]}</b> · {h["time"]}</small></div>',
                unsafe_allow_html=True,
            )
        hc1, hc2 = st.columns(2)
        hc1.download_button(
            "Export all",
            "\n".join(h["quote"] for h in ss.history) + "\n",
            file_name="quotes.txt",
            use_container_width=True,
        )
        if hc2.button("Clear history", use_container_width=True):
            ss.history = []
            st.rerun()
    else:
        st.caption("Generated quotes will appear here.")
