import os
import re
import pickle
import numpy as np
import tensorflow as tf
from datasets import load_dataset
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE).strip()
    return text


def load_pairs_from_hf(
    dataset_name: str = "Den4ikAI/russian_dialogues_2",
    split: str = "train",
    max_dialogs: int = 50000,
    max_pairs: int = 200000,
    min_len: int = 1,
    max_len: int = 30,
):
    ds = load_dataset(dataset_name)[split]
    pairs = []
    dialogs_used = 0

    for item in ds:
        if dialogs_used >= max_dialogs or len(pairs) >= max_pairs:
            break

        reps = item.get("sample", None)
        if not reps or not isinstance(reps, (list, tuple)) or len(reps) < 2:
            continue

        reps = [normalize_text(r) for r in reps if isinstance(r, str) and r.strip()]
        reps = [r for r in reps if r]

        if len(reps) < 2:
            continue

        dialogs_used += 1

        for i in range(len(reps) - 1):
            q, a = reps[i], reps[i + 1]
            q_len = len(q.split())
            a_len = len(a.split())
            if q_len < min_len or a_len < min_len:
                continue
            if q_len > max_len or a_len > max_len:
                continue
            pairs.append((q, a))
            if len(pairs) >= max_pairs:
                break

    return pairs


class Seq2SeqDialogModel:
    def __init__(
        self,
        seq_length: int = 20,
        max_words: int = 30000,
        emb_dim: int = 128,
        latent_dim: int = 256,
    ):
        self.tokenizer = None
        self.model = None
        self.encoder_model = None
        self.decoder_model = None

        self.seq_length = int(seq_length)
        self.vocab_size = 0

        self.emb_dim = int(emb_dim)
        self.latent_dim = int(latent_dim)
        self.max_words = int(max_words)

        self.START_TOKEN = "startseq"
        self.END_TOKEN = "endseq"
        self.UNK_TOKEN = "unk"

        self.enc_emb = None
        self.enc_lstm = None
        self.dec_emb = None
        self.dec_lstm = None
        self.dec_dense = None

    def fit(
        self,
        pairs,
        epochs: int = 10,
        seq_length: int | None = None,
        max_words: int | None = None,
        batch_size: int = 256,
    ):
        if seq_length is not None:
            self.seq_length = int(seq_length)
        if max_words is not None:
            self.max_words = int(max_words)

        questions = [normalize_text(q) for q, _ in pairs]
        answers = [f"{self.START_TOKEN} {normalize_text(a)} {self.END_TOKEN}" for _, a in pairs]

        self.tokenizer = Tokenizer(
            num_words=self.max_words,
            oov_token=self.UNK_TOKEN,
            lower=True,
            filters='!"#$%&()*+,-./:;=?@[\\]^`{|}~\t\n',
        )
        self.tokenizer.fit_on_texts(questions + answers)

        self.vocab_size = min(self.max_words, len(self.tokenizer.word_index) + 1)

        encoder_input = self.tokenizer.texts_to_sequences(questions)
        decoder_input = self.tokenizer.texts_to_sequences(answers)

        encoder_input = pad_sequences(encoder_input, maxlen=self.seq_length, padding="pre", truncating="pre")
        decoder_input = pad_sequences(decoder_input, maxlen=self.seq_length, padding="post", truncating="post")

        decoder_target = np.zeros_like(decoder_input, dtype=np.int32)
        decoder_target[:, :-1] = decoder_input[:, 1:]
        decoder_target[:, -1] = 0

        self.enc_emb = Embedding(self.vocab_size, self.emb_dim, mask_zero=True, name="enc_emb")
        self.enc_lstm = LSTM(self.latent_dim, return_state=True, name="enc_lstm")

        self.dec_emb = Embedding(self.vocab_size, self.emb_dim, mask_zero=True, name="dec_emb")
        self.dec_lstm = LSTM(self.latent_dim, return_sequences=True, return_state=True, name="dec_lstm")
        self.dec_dense = Dense(self.vocab_size, activation="softmax", name="out_dense")

        enc_inputs = Input(shape=(self.seq_length,), name="enc_in")
        enc_x = self.enc_emb(enc_inputs)
        _, state_h, state_c = self.enc_lstm(enc_x)

        dec_inputs = Input(shape=(self.seq_length,), name="dec_in")
        dec_x = self.dec_emb(dec_inputs)
        dec_out, _, _ = self.dec_lstm(dec_x, initial_state=[state_h, state_c])
        dec_out = self.dec_dense(dec_out)

        self.model = Model([enc_inputs, dec_inputs], dec_out)
        self.model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
        self.model.fit([encoder_input, decoder_input], decoder_target, epochs=epochs, batch_size=batch_size)

        self.encoder_model = Model(enc_inputs, [state_h, state_c])

        dec_infer_input = Input(shape=(1,), name="dec_token_in")
        dec_state_h_in = Input(shape=(self.latent_dim,), name="dec_h_in")
        dec_state_c_in = Input(shape=(self.latent_dim,), name="dec_c_in")

        dec_x2 = self.dec_emb(dec_infer_input)
        dec_out2, dec_h2, dec_c2 = self.dec_lstm(dec_x2, initial_state=[dec_state_h_in, dec_state_c_in])
        dec_out2 = self.dec_dense(dec_out2)

        self.decoder_model = Model(
            [dec_infer_input, dec_state_h_in, dec_state_c_in],
            [dec_out2, dec_h2, dec_c2],
        )

    def save(self, path="dialog_model"):
        os.makedirs(path, exist_ok=True)
        self.model.save(os.path.join(path, "dialog.keras"))
        meta = {
            "tokenizer": self.tokenizer,
            "seq_length": self.seq_length,
            "max_words": self.max_words,
            "START_TOKEN": self.START_TOKEN,
            "END_TOKEN": self.END_TOKEN,
            "UNK_TOKEN": self.UNK_TOKEN,
            "emb_dim": self.emb_dim,
            "latent_dim": self.latent_dim,
        }
        with open(os.path.join(path, "meta.pkl"), "wb") as f:
            pickle.dump(meta, f)

    def load(self, path="dialog_model"):
        self.model = tf.keras.models.load_model(os.path.join(path, "dialog.keras"))
        with open(os.path.join(path, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)

        self.tokenizer = meta["tokenizer"]
        self.seq_length = int(meta["seq_length"])
        self.max_words = int(meta.get("max_words", self.max_words))
        self.START_TOKEN = meta.get("START_TOKEN", self.START_TOKEN)
        self.END_TOKEN = meta.get("END_TOKEN", self.END_TOKEN)
        self.UNK_TOKEN = meta.get("UNK_TOKEN", self.UNK_TOKEN)
        self.emb_dim = int(meta.get("emb_dim", self.emb_dim))
        self.latent_dim = int(meta.get("latent_dim", self.latent_dim))

        self.vocab_size = min(self.max_words, len(self.tokenizer.word_index) + 1)

        self.enc_emb = self.model.get_layer("enc_emb")
        self.enc_lstm = self.model.get_layer("enc_lstm")
        self.dec_emb = self.model.get_layer("dec_emb")
        self.dec_lstm = self.model.get_layer("dec_lstm")
        self.dec_dense = self.model.get_layer("out_dense")

        enc_inputs = Input(shape=(self.seq_length,), name="enc_in_reload")
        enc_x = self.enc_emb(enc_inputs)
        _, state_h, state_c = self.enc_lstm(enc_x)
        self.encoder_model = Model(enc_inputs, [state_h, state_c])

        dec_infer_input = Input(shape=(1,), name="dec_token_in_reload")
        dec_state_h_in = Input(shape=(self.latent_dim,), name="dec_h_in_reload")
        dec_state_c_in = Input(shape=(self.latent_dim,), name="dec_c_in_reload")

        dec_x2 = self.dec_emb(dec_infer_input)
        dec_out2, dec_h2, dec_c2 = self.dec_lstm(dec_x2, initial_state=[dec_state_h_in, dec_state_c_in])
        dec_out2 = self.dec_dense(dec_out2)

        self.decoder_model = Model(
            [dec_infer_input, dec_state_h_in, dec_state_c_in],
            [dec_out2, dec_h2, dec_c2],
        )

    def _apply_top_k_top_p(self, probs: np.ndarray, top_k: int | None, top_p: float | None):
        probs = probs.astype(np.float64)

        if top_k is not None and int(top_k) > 0 and int(top_k) < probs.size:
            k = int(top_k)
            idx = np.argpartition(probs, -k)[-k:]
            mask = np.zeros_like(probs, dtype=bool)
            mask[idx] = True
            probs = np.where(mask, probs, 0.0)

        if top_p is not None and 0.0 < float(top_p) < 1.0:
            p = float(top_p)
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cumsum = np.cumsum(sorted_probs)
            cutoff = cumsum <= p
            if not np.any(cutoff):
                cutoff[0] = True
            allowed = sorted_idx[cutoff]
            mask = np.zeros_like(probs, dtype=bool)
            mask[allowed] = True
            probs = np.where(mask, probs, 0.0)

        s = probs.sum()
        if s <= 0:
            return probs
        return probs / s

    def reply(
        self,
        text: str,
        max_len: int = 20,
        temperature: float = 0.9,
        top_k: int | None = None,
        top_p: float | None = None,
    ):
        text = normalize_text(text)
        seq = self.tokenizer.texts_to_sequences([text])
        seq = pad_sequences(seq, maxlen=self.seq_length, padding="pre", truncating="pre")

        state_h, state_c = self.encoder_model.predict(seq, verbose=0)

        start_id = self.tokenizer.word_index.get(self.START_TOKEN, None)
        end_id = self.tokenizer.word_index.get(self.END_TOKEN, None)
        unk_id = self.tokenizer.word_index.get(self.UNK_TOKEN, None)

        if start_id is None:
            start_id = 1

        current = np.array([[start_id]], dtype=np.int32)
        out_words = []

        for _ in range(int(max_len)):
            probs, state_h, state_c = self.decoder_model.predict([current, state_h, state_c], verbose=0)
            probs = probs[0, 0, :]

            if start_id is not None and start_id < probs.size:
                probs[start_id] = 0.0
            if unk_id is not None and unk_id < probs.size:
                probs[unk_id] = 0.0

            probs = probs.astype(np.float64)
            s = probs.sum()
            if s <= 0:
                break
            probs = probs / s

            if temperature is not None and float(temperature) > 0 and float(temperature) != 1.0:
                probs = np.log(np.maximum(probs, 1e-12)) / float(temperature)
                probs = np.exp(probs)
                probs = probs / probs.sum()

            probs = self._apply_top_k_top_p(probs, top_k, top_p)
            if probs.sum() <= 0:
                break

            next_id = int(np.random.choice(probs.size, p=probs))

            if end_id is not None and next_id == end_id:
                break

            word = self.tokenizer.index_word.get(next_id, "")
            if not word:
                break
            if word in (self.START_TOKEN, self.END_TOKEN, self.UNK_TOKEN):
                break

            out_words.append(word)
            current = np.array([[next_id]], dtype=np.int32)

        return " ".join(out_words)
