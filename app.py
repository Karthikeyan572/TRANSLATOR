import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# Load model and tokenizers
# -------------------------------
@st.cache_resource
def load_resources():
    model = load_model("translator_model.h5")
    with open("eng_tokenizer.pkl", "rb") as f:
        eng_tokenizer = pickle.load(f)
    with open("fr_tokenizer.pkl", "rb") as f:
        fr_tokenizer = pickle.load(f)
    return model, eng_tokenizer, fr_tokenizer

model, eng_tokenizer, fr_tokenizer = load_resources()

# Get vocabulary sizes
max_eng_len = model.input_shape[1]  # max sequence length used during training
index_to_word = {v: k for k, v in fr_tokenizer.word_index.items()}

# -------------------------------
# Helper: translate English → French
# -------------------------------
def translate_sentence(sentence):
    seq = eng_tokenizer.texts_to_sequences([sentence.lower()])
    seq = pad_sequences(seq, maxlen=max_eng_len, padding='post')
    preds = model.predict(seq)

    pred_indices = np.argmax(preds[0], axis=1)
    words = []
    for idx in pred_indices:
        word = index_to_word.get(idx)
        if word is None or word == 'end':
            break
        words.append(word)
    return ' '.join(words)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌍 English → French Translator")
st.write("Enter an English sentence below and get its French translation:")

user_input = st.text_area("Enter English text here:", height=100)

if st.button("Translate"):
    if user_input.strip() == "":
        st.warning("Please enter a sentence.")
    else:
        with st.spinner("Translating..."):
            translation = translate_sentence(user_input)
        st.success("✅ Translation Complete!")
        st.write(f"**French:** {translation}")

st.caption("Built with TensorFlow + Streamlit 🚀")
