import re
import numpy as np
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Conv1D, GlobalMaxPooling1D, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def tokenize_docs(docs: List[str], num_words=10000, max_len=100):
    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(docs)
    sequences = tokenizer.texts_to_sequences(docs)
    padded = pad_sequences(sequences, maxlen=max_len, padding='post')
    return tokenizer, padded

def build_cnn_model(vocab_size, embed_dim=50, max_len=100, filters=128, kernel_size=5, dense_dim=100):
    inputs = Input(shape=(max_len,))
    x = Embedding(input_dim=vocab_size, output_dim=embed_dim, input_length=max_len)(inputs)
    x = Conv1D(filters=filters, kernel_size=kernel_size, activation='relu')(x)
    x = GlobalMaxPooling1D()(x)
    outputs = Dense(dense_dim, activation='linear')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

class NeuralEmbeddings:
    def __init__(self, docs: List[str], max_len=100):
        self.docs = [normalize_text(d) for d in docs]
        self.max_len = max_len
        self.tokenizer, self.sequences = tokenize_docs(self.docs, max_len=self.max_len)
        self.vocab_size = min(len(self.tokenizer.word_index) + 1, 10000)
        self.model = build_cnn_model(self.vocab_size, max_len=self.max_len)
        self.doc_vectors = None

    def train(self, epochs=10, batch_size=16):
        self.model.fit(self.sequences, np.zeros((len(self.sequences), self.model.output_shape[1])),
                       epochs=epochs, batch_size=batch_size, verbose=1)
        self.doc_vectors = self.model.predict(self.sequences)

    def most_similar(self, query: str, top_k=5) -> List[Tuple[int, float, str]]:
        if self.doc_vectors is None:
            raise RuntimeError("Сначала обучите модель методом train()")
        query_seq = self.tokenizer.texts_to_sequences([normalize_text(query)])
        query_pad = pad_sequences(query_seq, maxlen=self.max_len, padding='post')
        query_vec = self.model.predict(query_pad)
        sims = cosine_similarity(query_vec, self.doc_vectors)[0]
        idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i]), self.docs[i]) for i in idx]
