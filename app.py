import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- Load saved model and tokenizer ---
# Make sure you have saved them after training:
# model.save("text_gen_model.h5")
# with open("tokenizer.pkl", "wb") as f:
#     pickle.dump(tokenizer, f)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/hamlet_generation.h5")

@st.cache_resource
def load_tokenizer():
    with open("model/tokenizer.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()
tokenizer = load_tokenizer()

# Load max sequence length (save it during training in a file, e.g. max_seq_len.pkl)
with open("model/max_seq_len.pkl", "rb") as f:
    max_seq_length = pickle.load(f)

# --- Prediction function ---
def generate_text(text: str, n_word: int) -> str:
    for _ in range(n_word):
        token_text = tokenizer.texts_to_sequences([text])[0]
        padded_input = pad_sequences([token_text], maxlen=max_seq_length, padding="pre")
        output_prob = model.predict(padded_input, verbose=0)
        pos = np.argmax(output_prob)

        # Map index to word
        for word, index in tokenizer.word_index.items():
            if index == pos:
                text += " " + word
                break
    return text

# --- Streamlit UI ---
st.title("LSTM Text Generator")

seed_text = st.text_input("Enter your seed text:", "You come most")
n_words = st.number_input("How many words to generate?", min_value=1, max_value=50, value=4, step=1)

if st.button("Generate"):
    result = generate_text(seed_text, n_words)
    st.subheader("Generated Text:")
    st.write(result)
