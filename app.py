import re
import keras
import numpy as np
import streamlit as st

MAX_FEATURES = 20000
MAXLEN = 200

st.set_page_config(page_title="IMDB Sentiment Analyzer", layout="centered")
st.title("IMDB Movie Review Sentiment")
st.caption("Bidirectional LSTM")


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
        x = encode_review(review, word_index)
        prob = float(model.predict(x, verbose=0)[0][0])
        label = "Positive (1)" if prob >= 0.5 else "Negative (0)"
        confidence = prob if prob >= 0.5 else 1.0 - prob

        st.subheader(label)
        st.progress(confidence)
        st.write(f"Raw sigmoid score: {prob:.4f}")