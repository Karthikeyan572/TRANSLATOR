# 🗣️ English → French Translator (Streamlit App)

## 🌍 Overview
A Streamlit web app that translates **English sentences into French** using a **Neural Machine Translation (Seq2Seq LSTM)** model trained with TensorFlow/Keras.

---

## ⚙️ Features
- 🧠 Neural machine translation (Encoder–Decoder LSTM)
- 💬 Translate any English text to French instantly
- 🖥️ Built with Streamlit for interactive UI
- ⚡ Loads pretrained model for fast inference

---

## 🗂️ Project Structure
translator_project/
├── app.py
├── translator_model.h5
├── eng_tokenizer.pkl
├── fr_tokenizer.pkl
├── eng_-french(1).csv
└── README.md


---

## 🧰 Installation
### 1. Clone or copy the project
```bash
git clone <your-repo-url>
cd translator_project


2. Install dependencies
pip install streamlit tensorflow numpy pickle5

3. Save your model and tokenizers (in your notebook)
model.save("translator_model.h5")

import pickle
with open("eng_tokenizer.pkl", "wb") as f:
    pickle.dump(eng_tokenizer, f)
with open("fr_tokenizer.pkl", "wb") as f:
    pickle.dump(fr_tokenizer, f)

🚀 Running the App
streamlit run app.py

🧠 Model Info

Architecture: Encoder–Decoder LSTM

Loss Function: sparse_categorical_crossentropy

Optimizer: Adam (learning_rate=0.001)

Metrics: Accuracy

🛠️ Future Enhancements

Add attention mechanism for better accuracy

Add text-to-speech output

Support more languages

🧑‍💻 Author

Karthikeyan S
College Project – Neural Machine Translation using TensorFlow & Streamlit