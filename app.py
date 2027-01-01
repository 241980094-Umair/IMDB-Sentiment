import base64
import re
from pathlib import Path
import keras
import numpy as np
import streamlit as st

MAX_FEATURES = 20000
MAXLEN = 200

st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🌅", layout="centered")

STYLE = """
<style>
:root { --p: 0; }
.stApp { background: #1b1038; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { position: relative; z-index: 2; max-width: 760px; padding-top: 3.5rem; padding-bottom: 2rem; }
.scene { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.sky { position: absolute; inset: 0; }
.day { background: linear-gradient(#3a6ea5, #e8875a 65%, #ffc46b); }
.dusk { background: linear-gradient(#3b1f5c, #b83b6b 55%, #ff7a45); opacity: clamp(0, calc(var(--p) * 2.2), 1); }
.night { background: linear-gradient(#070b24, #1b1448 60%, #4a2364); opacity: clamp(0, calc((var(--p) - .5) * 2.2), 1); }
.sun { position: absolute; left: calc(68% - var(--p) * 20%); top: 12vh; width: 130px; height: 130px; border-radius: 50%;
  background: radial-gradient(circle, #fff6c2, #ffb347 55%, #ff5e62);
  transform: translateY(calc(var(--p) * 95vh)); animation: glow 4s ease-in-out infinite; }
@keyframes glow { 50% { box-shadow: 0 0 90px 35px rgba(255,150,80,.55); } 0%, 100% { box-shadow: 0 0 45px 12px rgba(255,150,80,.4); } }
.art { position: absolute; inset: 0; background: center bottom / cover no-repeat; mix-blend-mode: multiply; }
.stars { position: absolute; inset: 0; opacity: clamp(0, calc((var(--p) - .45) * 2.5), 1); }
.star { position: absolute; width: 3px; height: 3px; border-radius: 50%; background: #fff; animation: twinkle 2.4s ease-in-out infinite; }
@keyframes twinkle { 50% { opacity: .15; transform: scale(.6); } }
.shoot { position: absolute; top: 12%; left: 85%; width: 110px; height: 2px; background: linear-gradient(90deg, #fff, transparent);
  transform: rotate(-25deg); opacity: 0; animation: shoot 6s linear infinite; }
@keyframes shoot { 0% { opacity: 0; translate: 0 0; } 3% { opacity: 1; } 18%, 100% { opacity: 0; translate: -55vw 26vw; } }
.bird { position: absolute; left: -40px; width: 40px; height: 16px; animation: fly 18s linear infinite; }
.bird::before, .bird::after { content: ""; position: absolute; top: 0; width: 20px; height: 11px; border-top: 3px solid #2a1538;
  border-radius: 50%; animation: flap .7s ease-in-out infinite; }
.bird::before { left: 0; transform-origin: right; }
.bird::after { right: 0; transform-origin: left; }
@keyframes fly { to { translate: calc(100vw + 80px) -8vh; } }
@keyframes flap { 50% { scale: 1 .25; } }
.wave { position: absolute; bottom: 0; left: 0; width: 200%; height: 90px; animation: drift 12s linear infinite; }
.wave.back { bottom: 14px; opacity: .5; animation-duration: 20s; animation-direction: reverse; }
@keyframes drift { to { transform: translateX(-50%); } }

.hero { text-align: center; margin-bottom: 1rem; animation: rise .6s ease-out both; }
.hero-text { background: rgba(20,10,40,.72); border-radius: 18px; padding: .9rem 1.2rem; }
.hero h1 { color: #fff; margin: 0; font-size: clamp(1.8rem, 3.2vw, 2.6rem); line-height: 1.15; text-shadow: 0 4px 18px rgba(0,0,0,.35);  }
.hero p { color: #fff3e0; }
.hint { display: inline-block; color: #fff; animation: bob 1.6s ease-in-out infinite; }
@keyframes bob { 50% { translate: 0 8px; } }
@keyframes rise { from { opacity: 0; transform: translateY(30px); } }

[data-testid="stTextArea"] label p { color: #fff; font-weight: 600; }
[data-testid="stTextArea"] textarea { background: rgba(255,255,255,.93); color: #2a1538; -webkit-text-fill-color: #2a1538; caret-color: #2a1538; }
[data-testid="stTextArea"] textarea::placeholder { -webkit-text-fill-color: #7a6a86; }
.stButton button { width: 100%; border: 0; color: #fff; font-weight: 700; border-radius: 999px;
  background: linear-gradient(90deg, #ff5e62, #ff9966, #c471ed, #ff5e62); background-size: 300% 100%; animation: shimmer 5s linear infinite; }
.stButton button:hover { color: #fff; transform: scale(1.02); box-shadow: 0 8px 24px rgba(255,94,98,.5); }
@keyframes shimmer { to { background-position: 300% 0; } }

.card { background: rgba(20,10,40,.55); backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,.18);
  border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 1rem; color: #fff; }
.card h3 { color: #fff; margin: 0; padding: 0; }
.result { text-align: center; animation: pop .6s cubic-bezier(.2,1.6,.4,1) both; }
.face { font-size: 3.5rem; }
.bar { height: 12px; max-width: 420px; border-radius: 99px; background: rgba(255,255,255,.2); overflow: hidden; margin: .8rem auto 0; }
.bar div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #ffb347, #ff5e62); animation: fill 1.4s ease-out both; }
@keyframes pop { from { opacity: 0; transform: scale(.6); } }
@keyframes fill { from { width: 0; } }
.burst { position: fixed; inset: 0; pointer-events: none; z-index: 50; overflow: hidden; }
.burst span { position: absolute; font-size: 1.8rem; opacity: 0; animation-duration: 3s; animation-timing-function: ease-in; animation-fill-mode: forwards; }
.up span { bottom: -50px; animation-name: up; }
.down span { top: -50px; animation-name: down; }
@keyframes up { 10% { opacity: 1; } to { opacity: 0; transform: translateY(-100vh) rotate(200deg); } }
@keyframes down { 10% { opacity: 1; } to { opacity: 0; transform: translateY(100vh); } }

.reveal { opacity: 0; transform: translateY(50px); transition: opacity .7s, transform .7s; }
.reveal.show { opacity: 1; transform: none; }
.spacer { height: 1rem; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01s !important; animation-iteration-count: 1 !important; transition: none !important; }
  .burst { display: none; }
}
</style>
"""

SCRIPT = """
<script>
(() => {
  const win = window.frameElement ? window.parent : window;
  const doc = win.document;
  const root = doc.documentElement;
  const update = () => {
    const box = [doc.querySelector('[data-testid="stMain"]'), doc.scrollingElement]
      .find(el => el && el.scrollHeight > el.clientHeight + 5);
    if (box) {
      root.style.setProperty('--p', Math.min(1, box.scrollTop / (box.scrollHeight - box.clientHeight)));
    }
    doc.querySelectorAll('.reveal').forEach(el => {
      if (el.getBoundingClientRect().top < win.innerHeight * 0.92) el.classList.add('show');
    });
  };
  if (window.sunsetTimer) clearInterval(window.sunsetTimer);
  if (win.sunsetScroll) doc.removeEventListener('scroll', win.sunsetScroll, true);
  win.sunsetScroll = update;
  doc.addEventListener('scroll', update, true);
  window.sunsetTimer = setInterval(update, 300);
  update();
})();
</script>
"""


def scene() -> str:
    art = base64.b64encode(Path(__file__).with_name("background.png").read_bytes()).decode()
    stars = "".join(
        f'<i class="star" style="left:{(i * 37) % 100}%;top:{(i * 53) % 65}%;animation-delay:{(i % 12) / 5}s"></i>'
        for i in range(70)
    )
    birds = "".join(
        f'<i class="bird" style="top:{top}vh;animation-delay:{delay}s"></i>'
        for top, delay in [(20, 0), (24, 1.2), (17, 2.1), (38, 8), (41, 9)]
    )
    path = "M0 50 Q150 0 300 50 T600 50 T900 50 T1200 50 V100 H0Z"
    waves = "".join(
        f'<svg class="wave {cls}" viewBox="0 0 1200 100" preserveAspectRatio="none"><path d="{path}" fill="{color}"/></svg>'
        for cls, color in [("back", "#6b2c6f"), ("", "#1b1038")]
    )
    return (
        '<div class="scene"><div class="sky day"></div><div class="sky dusk"></div><div class="sky night"></div>'
        f'<div class="stars">{stars}<i class="shoot"></i></div><div class="sun"></div><div class="art" style="background-image:url(data:image/png;base64,{art})"></div>{birds}{waves}</div>'
    )




@st.cache_resource
def load_assets():
    model = keras.models.load_model("imdb_bilstm.keras")
    word_index = keras.datasets.imdb.get_word_index()
    return model, word_index


def encode_review(text: str, word_index: dict) -> np.ndarray:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    seq = [1]  # <START>
    for tok in tokens:
        idx = word_index.get(tok)
        if idx is not None:
            shifted = idx + 3
            seq.append(shifted if shifted < MAX_FEATURES else 2)  # <UNK>
        else:
            seq.append(2)
    return keras.utils.pad_sequences([seq], maxlen=MAXLEN)


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(scene(), unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="hero-text"><h1>IMDB Movie Review Sentiment</h1>',
    unsafe_allow_html=True,
)

model, word_index = load_assets()

review = st.text_area(
    "Enter a movie review",
    height=160,
    placeholder="Worst mistake of my life... or An absolute masterpiece...",
)

if st.button("Predict sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        with st.spinner("Loading.."):
            x = encode_review(review, word_index)
            prob = float(model.predict(x, verbose=0)[0][0])
        positive = prob >= 0.5
        label = "Positive" if positive else "Negative"
        confidence = prob if positive else 1.0 - prob
        face = "" if positive else ""
        st.session_state.run = st.session_state.get("run", 0) + 1

        score_pct = confidence * 100

        st.markdown(
            f'<div class="card result">'
            f'<div class="face">{face}</div>'
            f'<h3>{label}</h3>'
            f'<p class="score">Score: <b>{prob:.4f}</b> ({score_pct:.1f}% confidence)</p>'
            f'<div class="bar"><div style="width:{score_pct:.1f}%"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        
st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

try:
    st.html(SCRIPT, unsafe_allow_javascript=True)
except TypeError:
    import streamlit.components.v1 as components

    components.html(SCRIPT, height=0)
