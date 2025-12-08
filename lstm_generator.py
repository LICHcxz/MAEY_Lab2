import os
import re
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class LSTMTextGenerator:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.seq_length = 40
        self.vocab_size = 0

    def fit(self, docs, epochs=20, seq_length=40, max_words=30000):
        self.seq_length = seq_length

        text = " ".join(normalize_text(d) for d in docs)

        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<unk>")
        self.tokenizer.fit_on_texts([text])

        self.vocab_size = min(max_words, len(self.tokenizer.word_index) + 1)

        token_list = self.tokenizer.texts_to_sequences([text])[0]

        sequences = []
        for i in range(seq_length, len(token_list)):
            seq = token_list[i - seq_length:i + 1]
            sequences.append(seq)

        sequences = np.array(sequences, dtype=np.int32)
        X = sequences[:, :-1]
        y = sequences[:, -1]

        self.model = Sequential()
        self.model.add(Embedding(self.vocab_size, 50, input_length=seq_length))
        self.model.add(LSTM(150, return_sequences=False))
        self.model.add(Dense(self.vocab_size, activation='softmax'))

        self.model.compile(
            loss='sparse_categorical_crossentropy',
            optimizer='adam'
        )

        print(f"Начало обучения модели LSTM на {len(sequences)} последовательностях...")
        self.model.fit(X, y, epochs=epochs, batch_size=128)

    def save(self, path="model"):
        os.makedirs(path, exist_ok=True)
        self.model.save(os.path.join(path, "model.keras"))
        with open(os.path.join(path, "tokenizer.pkl"), "wb") as f:
            pickle.dump((self.tokenizer, self.seq_length, self.vocab_size), f)
        print("Модель сохранена.")

    def load(self, path="model"):
        model_path = os.path.abspath(os.path.join(path, "model.keras"))
        print(f"Загружаю модель из пути: {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        tokenizer_path = os.path.abspath(os.path.join(path, "tokenizer.pkl"))
        with open(tokenizer_path, "rb") as f:
            loaded = pickle.load(f)
            self.tokenizer = loaded[0] if isinstance(loaded, tuple) else loaded
            
        print("Модель загружена.")

    def generate(self, seed_text, length=100):
        result = seed_text

        oov_index = None
        for w, idx in self.tokenizer.word_index.items():
            if w == "<unk>":
                oov_index = idx
                break

        for _ in range(length):
            token_list = self.tokenizer.texts_to_sequences(
                [normalize_text(result)]
            )[-1]

            token_list = pad_sequences(
                [token_list[-self.seq_length:]],
                maxlen=self.seq_length
            )

            predicted = self.model.predict(token_list, verbose=0)[0]

            if oov_index is not None and oov_index < len(predicted):
                predicted[oov_index] = 0.0

            s = predicted.sum()
            if s == 0:
                break
            probs = predicted / s

            next_index = np.random.choice(len(probs), p=probs)

            next_word = self.tokenizer.index_word.get(next_index, "")
            if not next_word:
                break

            result += " " + next_word

        return result
