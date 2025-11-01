from typing import List, Tuple, Optional
import re
import os

import numpy as np
from gensim.models import Word2Vec, Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from sklearn.metrics.pairwise import cosine_similarity

try:
    from nltk.tokenize import word_tokenize
    _nltk_available = True
except Exception:
    _nltk_available = False


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def simple_tokenize(text: str) -> List[str]:
    text = normalize_text(text)
    if _nltk_available:
        try:
            return [tok for tok in word_tokenize(text) if tok.strip()]
        except Exception:
            return [tok for tok in text.split() if tok.strip()]
    else:
        return [tok for tok in text.split() if tok.strip()]


class EmbeddingsAnalyzer:
    def __init__(self,
                 docs: Optional[List[str]] = None,
                 doc2vec_params: dict = None,
                 word2vec_params: dict = None):
        self.docs = docs or []
        self.doc2vec_model: Optional[Doc2Vec] = None
        self.word2vec_model: Optional[Word2Vec] = None
        self.doc_vectors = None
        self.doc2vec_params = doc2vec_params or {
            'vector_size': 100, 'window': 5, 'min_count': 2, 'epochs': 40, 'dm': 1}
        self.word2vec_params = word2vec_params or {
            'vector_size': 100, 'window': 5, 'min_count': 2, 'epochs': 20, 'workers': 1}

    def prepare_tagged_documents(self) -> List[TaggedDocument]:
        tagged = []
        for i, d in enumerate(self.docs):
            tokens = simple_tokenize(d)
            tagged.append(TaggedDocument(words=tokens, tags=[str(i)]))
        return tagged

    def prepare_tokenized_docs(self) -> List[List[str]]:
        return [simple_tokenize(d) for d in self.docs]

    def train_doc2vec(self, save_path: Optional[str] = None):
        tagged = self.prepare_tagged_documents()
        model = Doc2Vec(vector_size=self.doc2vec_params.get('vector_size', 100),
                        window=self.doc2vec_params.get('window', 5),
                        min_count=self.doc2vec_params.get('min_count', 2),
                        epochs=self.doc2vec_params.get('epochs', 40),
                        dm=self.doc2vec_params.get('dm', 1))
        model.build_vocab(tagged)
        model.train(tagged, total_examples=model.corpus_count,
                    epochs=model.epochs)
        self.doc2vec_model = model

        self.doc_vectors = np.vstack(
            [model.dv[str(i)] for i in range(len(self.docs))])
        if save_path:
            model.save(save_path)
        return model

    def train_word2vec(self, save_path: Optional[str] = None):
        tokenized = self.prepare_tokenized_docs()
        model = Word2Vec(vector_size=self.word2vec_params.get('vector_size', 100),
                         window=self.word2vec_params.get('window', 5),
                         min_count=self.word2vec_params.get('min_count', 2),
                         workers=self.word2vec_params.get('workers', 1))
        model.build_vocab(tokenized)
        model.train(tokenized, total_examples=model.corpus_count,
                    epochs=self.word2vec_params.get('epochs', 20))
        self.word2vec_model = model
        if save_path:
            model.save(save_path)
        self.doc_vectors = self._compute_avg_word_vectors(tokenized)
        return model

    def _compute_avg_word_vectors(self, tokenized_docs: List[List[str]]) -> np.ndarray:
        if self.word2vec_model is None:
            raise RuntimeError("Модель Word2Vec не обучена или не загружена.")
        vectors = []
        for tokens in tokenized_docs:
            vecs = []
            for t in tokens:
                if t in self.word2vec_model.wv:
                    vecs.append(self.word2vec_model.wv[t])
            if vecs:
                avg = np.mean(vecs, axis=0)
            else:
                avg = np.zeros(self.word2vec_model.vector_size, dtype=float)
            vectors.append(avg)
        return np.vstack(vectors) if vectors else np.zeros((0, self.word2vec_model.vector_size))

    def load_doc2vec(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Файл модели Doc2Vec не найден: {path}")
        self.doc2vec_model = Doc2Vec.load(path)
        available_tags = list(self.doc2vec_model.dv.index_to_key)
        vectors = []
        for i in range(len(self.docs)):
            tag = str(i)
            if tag in available_tags:
                vectors.append(self.doc2vec_model.dv[tag])
            else:
                vectors.append(np.zeros(self.doc2vec_model.vector_size))
        self.doc_vectors = np.vstack(vectors)
        return self.doc2vec_model

    def load_word2vec(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Файл модели Word2Vec не найден: {path}")
        self.word2vec_model = Word2Vec.load(path)
        if self.docs:
            tokenized = self.prepare_tokenized_docs()
            self.doc_vectors = self._compute_avg_word_vectors(tokenized)
        return self.word2vec_model

    def _query_doc2vec_vector(self, query: str) -> np.ndarray:
        if self.doc2vec_model is None:
            raise RuntimeError("Модель Doc2Vec не загружена или не обучена.")
        tokens = simple_tokenize(query)
        return self.doc2vec_model.infer_vector(tokens)

    def _query_word2vec_vector(self, query: str) -> np.ndarray:
        if self.word2vec_model is None:
            raise RuntimeError("Модель Word2Vec не загружена или не обучена.")
        tokens = simple_tokenize(query)
        vecs = [self.word2vec_model.wv[t]
                for t in tokens if t in self.word2vec_model.wv]
        if vecs:
            return np.mean(vecs, axis=0)
        else:
            return np.zeros(self.word2vec_model.vector_size, dtype=float)

    def most_similar_docs(self, query: str, top_k: int = 5, method: str = 'doc2vec') -> List[Tuple[int, float, str]]:
        if self.doc_vectors is None or self.doc_vectors.shape[0] == 0:
            raise RuntimeError(
                "Векторное представление документов не подготовлено. Сначала обучите или загрузите модель.")
        if method == 'doc2vec':
            qv = self._query_doc2vec_vector(query)
        elif method == 'word2vec':
            qv = self._query_word2vec_vector(query)
        else:
            raise ValueError("Аргумент method должен быть 'doc2vec' или 'word2vec'.")

        sims = cosine_similarity(qv.reshape(1, -1), self.doc_vectors)[0]
        idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i]), self.docs[i]) for i in idx]

    def top_words(self, top_n: int = 20) -> List[Tuple[str, int]]:
        if self.word2vec_model is None:
            raise RuntimeError("Модель Word2Vec не загружена или не обучена.")
        word_counts = [(w, self.word2vec_model.wv.get_vecattr(w, "count") if hasattr(self.word2vec_model.wv, "get_vecattr") else 0)
                       for w in list(self.word2vec_model.wv.index_to_key)]
        word_counts.sort(key=lambda x: -x[1])
        return word_counts[:top_n]