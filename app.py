"""Streamlit app for the Bi-GRU multilingual translator.

Needs translator.weights.h5 and vocab.pkl (saved by the training notebook)
in the same folder as this file.
"""
import pickle
import re
import unicodedata
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers

HERE = Path(__file__).parent
WEIGHTS = HERE / "translator.weights.h5"
VOCAB = HERE / "vocab.pkl"
NAMES = {"es": "Spanish", "fr": "French", "de": "German", "hi": "Hindi"}


# ---- Must match the training notebook ----
def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("<", " ").replace(">", " ")
    text = re.sub(r'([.,!?;:¿¡"()।])', r" \1 ", text)
    return " ".join(text.split())


class Encoder(layers.Layer):
    def __init__(self, embedding, units):
        super().__init__()
        self.embedding = embedding
        self.gru = layers.Bidirectional(
            layers.GRU(units, return_sequences=True, return_state=True))

    def call(self, x):
        mask = x != 0
        output, state_f, state_b = self.gru(self.embedding(x), mask=mask)
        return output, tf.concat([state_f, state_b], axis=-1), mask


class Decoder(layers.Layer):
    def __init__(self, embedding, vocab_size, units):
        super().__init__()
        self.embedding = embedding
        self.gru = layers.GRU(units, return_sequences=True, return_state=True)
        self.attention = layers.AdditiveAttention()
        self.combine = layers.Dense(units, activation="tanh")
        self.dropout = layers.Dropout(0.3)
        self.out = layers.Dense(vocab_size)

    def call(self, x, enc_output, enc_mask, state, training=False):
        mask = x != 0
        y, state = self.gru(self.embedding(x), mask=mask, initial_state=state)
        context = self.attention([y, enc_output], mask=[mask, enc_mask])
        y = self.combine(tf.concat([y, context], axis=-1))
        return self.out(self.dropout(y, training=training)), state


class Translator(tf.keras.Model):
    def __init__(self, vocab_size, embed_dim, units):
        super().__init__()
        embedding = layers.Embedding(vocab_size, embed_dim)
        self.encoder = Encoder(embedding, units)
        self.decoder = Decoder(embedding, vocab_size, 2 * units)

    def call(self, inputs, training=False):
        src, tgt = inputs
        enc_output, state, mask = self.encoder(src)
        logits, _ = self.decoder(tgt, enc_output, mask, state, training=training)
        return logits
# ------------------------------------------


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    with open(VOCAB, "rb") as f:   # only load a vocab.pkl you created yourself
        meta = pickle.load(f)
    vectorizer = layers.TextVectorization(
        standardize=None, split="whitespace", vocabulary=meta["words"])
    vocab = vectorizer.get_vocabulary()
    model = Translator(len(vocab), meta.get("embed_dim", 256), meta.get("units", 256))
    dummy = tf.ones((1, 2), tf.int64)
    model((dummy, dummy))          # create the variables before loading them
    model.load_weights(WEIGHTS)
    return model, vectorizer, vocab, meta


def translate(sentence, lang, model, vectorizer, vocab, max_words):
    start, end = vocab.index("[start]"), vocab.index("[end]")
    src = vectorizer(tf.constant([f"<2{lang}> {normalize(sentence)}"]))
    enc_output, state, mask = model.encoder(src)
    token = tf.constant([[start]], tf.int64)
    words = []
    for _ in range(max_words + 5):
        logits, state = model.decoder(token, enc_output, mask, state)
        scores = logits[0, -1].numpy()
        scores[[0, 1, start]] = -1e9
        idx = int(np.argmax(scores))
        if idx == end:
            break
        words.append(vocab[idx])
        token = tf.constant([[idx]], tf.int64)
    return " ".join(words)


def tidy(text):
    """Remove the spaces around punctuation and capitalise the first letter."""
    text = re.sub(r" ([.,!?;:)।])", r"\1", text)
    text = re.sub(r"([¿¡(]) ", r"\1", text)
    for i, char in enumerate(text):
        if char.isalpha():
            return text[:i] + char.upper() + text[i + 1:]
    return text


def main():
    st.set_page_config(page_title="Multilingual Translator", page_icon="🌍")
    st.title("🌍 Multilingual Translator")
    st.caption("English to multiple languages · Bi-GRU with attention")

    missing = [p.name for p in (WEIGHTS, VOCAB) if not p.exists()]
    if missing:
        st.error(f"Missing file(s): {', '.join(missing)}. "
                 "Train the notebook and put them next to app.py.")
        st.stop()

    model, vectorizer, vocab, meta = load_model()
    max_words = meta.get("max_words", 20)

    lang = st.selectbox("Translate into", meta["languages"],
                        format_func=lambda code: NAMES.get(code, code))
    text = st.text_area("English text", max_chars=1000,
                        placeholder="Where is the station?")

    if st.button("Translate", type="primary"):
        if not text.strip():
            st.warning("Enter some text first.")
            return
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s]
        if any(len(normalize(s).split()) > max_words for s in sentences):
            st.warning(f"Sentences over {max_words} words and punctuation marks "
                       "may be translated poorly.")
        known = set(vocab)
        unknown = [w for w in normalize(text).split() if w not in known]
        if unknown:
            st.info("Words the model doesn't know: " + ", ".join(dict.fromkeys(unknown)))
        with st.spinner("Translating..."):
            result = " ".join(
                tidy(translate(s, lang, model, vectorizer, vocab, max_words))
                for s in sentences)
        st.subheader("Translation")
        st.text(result)


if __name__ == "__main__":
    main()
