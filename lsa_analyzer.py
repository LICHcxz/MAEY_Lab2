# coding: utf-8
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.metrics.pairwise import cosine_similarity

# Stemming support
try:
    from nltk.stem.snowball import SnowballStemmer
    _nltk_available = True
except:
    SnowballStemmer = None
    _nltk_available = False

# Простейший список русских стоп-слов
RUSSIAN_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а",
    "то", "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же",
    "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот", "от",
    "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже",
    "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть", "был", "него",
    "до", "вас", "нибудь", "опять", "уж", "вам", "ведь", "там", "потом",
    "себя", "ничего", "ей", "может", "они", "тут", "где", "есть", "надо",
    "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без",
    "будто", "чего", "раз", "тоже", "себе", "под", "будет", "ж", "тогда",
    "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним",
    "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее",
    "сейчас", "были", "куда", "зачем", "всех", "никогда", "можно",
    "при", "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего", "них",
    "какая", "много", "разве", "три", "эту", "моя", "впрочем", "хорошо",
    "свою", "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя",
    "такой", "им", "более", "всегда", "конечно", "всю", "между"
}

class StemmedTfidfVectorizer(TfidfVectorizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if _nltk_available and SnowballStemmer is not None:
            self.stemmer = SnowballStemmer("russian")
        else:
            self.stemmer = None

    def build_analyzer(self):
        analyzer = super().build_analyzer()
        if not self.stemmer:
            return analyzer

        def stemmed_analyzer(doc):
            for token in analyzer(doc):
                yield self.stemmer.stem(token)
        return stemmed_analyzer

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

class LSAAnalyzer:
    def __init__(self, n_topics=10):
        self.vectorizer = StemmedTfidfVectorizer(stop_words=RUSSIAN_STOPWORDS)
        self.svd = TruncatedSVD(n_components=n_topics, random_state=42)
        self.pipeline = make_pipeline(self.svd, Normalizer(copy=False))
        self.documents = []
        self.doc_vectors = None

    def fit(self, docs):
        self.documents = [normalize_text(d) for d in docs]
        tfidf = self.vectorizer.fit_transform(self.documents)
        self.doc_vectors = self.pipeline.fit_transform(tfidf)

    def most_similar(self, query, top_k=5):
        query_norm = normalize_text(query)
        query_vec = self.pipeline.transform(self.vectorizer.transform([query_norm]))
        sims = cosine_similarity(query_vec, self.doc_vectors)[0]
        idx = np.argsort(-sims)[:top_k]
        return [(self.documents[i], float(sims[i])) for i in idx]
