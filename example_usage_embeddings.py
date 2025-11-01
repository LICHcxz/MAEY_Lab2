import os
from embeddings_analyzer import EmbeddingsAnalyzer

DOC2VEC_PATH = "doc2vec.model"
WORD2VEC_PATH = "word2vec.model"
DOCS_PATH = "docs.txt"


def load_docs(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл с документами не найден: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    docs = load_docs(DOCS_PATH)
    analyzer = EmbeddingsAnalyzer(docs)

    has_doc2vec = os.path.exists(DOC2VEC_PATH)
    has_word2vec = os.path.exists(WORD2VEC_PATH)

    if has_doc2vec or has_word2vec:
        print(
            "Найдены сохранённые модели. Выберите действие:\n"
            "  d — загрузить только Doc2Vec\n"
            "  w — загрузить только Word2Vec\n"
            "  a — загрузить обе модели (рекомендуется)\n"
            "  n — обучить модели заново\n"
            "  o — использовать уже обученные модели без повторной загрузки\n"
        )
        choice = input("Ваш выбор [d/w/a/n/o]: ").strip().lower()

        if choice == "d" and has_doc2vec:
            print("Загрузка Doc2Vec...")
            analyzer.load_doc2vec(DOC2VEC_PATH)
            print("Doc2Vec загружен.\n")

        elif choice == "w" and has_word2vec:
            print("Загрузка Word2Vec...")
            analyzer.load_word2vec(WORD2VEC_PATH)
            print("Word2Vec загружен.\n")

        elif choice == "a":
            if has_doc2vec:
                print("Загрузка Doc2Vec...")
                analyzer.load_doc2vec(DOC2VEC_PATH)
                print("Doc2Vec загружен.")
            if has_word2vec:
                print("Загрузка Word2Vec...")
                analyzer.load_word2vec(WORD2VEC_PATH)
                print("Word2Vec загружен.\n")

        elif choice == "n":
            print("🔁 Переобучение моделей...")
            analyzer.train_doc2vec(DOC2VEC_PATH)
            analyzer.train_word2vec(WORD2VEC_PATH)
            print("Новые модели обучены и сохранены.\n")

        elif choice == "o":
            print("Используются ранее обученные модели без переобучки.\n")
            
            if has_doc2vec:
                analyzer.load_doc2vec(DOC2VEC_PATH)
                print("Doc2Vec загружен.")
            if has_word2vec:
                analyzer.load_word2vec(WORD2VEC_PATH)
                print("Word2Vec загружен.")
            
            if analyzer.doc2vec_model and analyzer.doc_vectors is None:
                analyzer.doc_vectors = analyzer._compute_avg_word_vectors(
                    analyzer.prepare_tokenized_docs()
                )
            elif analyzer.word2vec_model and analyzer.doc_vectors is None:
                analyzer.doc_vectors = analyzer._compute_avg_word_vectors(
                    analyzer.prepare_tokenized_docs()
                )


        else:
            print("Неверный выбор. Ничего не загружено.\n")

    else:
        print("Модели не найдены. Начинается обучение...\n")
        analyzer.train_doc2vec(DOC2VEC_PATH)
        analyzer.train_word2vec(WORD2VEC_PATH)
        print("Новые модели обучены и сохранены.\n")

    print("Готово. Введите запрос для поиска похожих документов.\n")
    print("Формат: <метод>;<число результатов>;<текст запроса>\n")
    print("Пример:  doc2vec;5;Покупки через интернет экономят время\n"
          "Пример:  word2vec;3;Я люблю путешествовать\n")
    print("Для выхода оставьте строку пустой и нажмите Enter.\n")

    while True:
        query = input("> ").strip()
        if not query:
            print("Выход.")
            break

        try:
            parts = query.split(";", 2)
            if len(parts) != 3:
                print("Формат неверный. Используйте: <метод>;<число>;<текст>")
                continue

            method, top_k, text = parts
            method = method.strip().lower()
            top_k = int(top_k.strip())
            text = text.strip()

            results = analyzer.most_similar_docs(text, top_k=top_k, method=method)

            print(f"\nРезультаты ({method}, топ {top_k}):")
            for i, (idx, score, doc_text) in enumerate(results):
                print(f"[{i}] {score:.3f} — {doc_text}")
            print()

        except Exception as e:
            print(f"Ошибка при поиске: {e}\n")


if __name__ == "__main__":
    main()