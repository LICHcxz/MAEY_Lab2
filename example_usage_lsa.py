from lsa_analyzer import LSAAnalyzer, normalize_text

def load_docs(path="docs.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            docs = [line.strip() for line in f if line.strip()]
        return docs
    except FileNotFoundError:
        print(f"Файл {path} не найден. Создайте docs.txt с текстами для обучения.")
        return []

def main():
    docs = load_docs()
    if not docs:
        print("Нет данных для обучения. Завершение работы.")
        return

    analyzer = LSAAnalyzer(n_topics=15)
    analyzer.fit(docs)

    print("Программа обучена. Введите фразу для поиска похожих по смыслу текстов.")
    print("Для выхода просто нажмите Enter.")
    
    while True:
        query = input("> ").strip()
        if not query:
            print("Выход.")
            break
        results = analyzer.most_similar(query, top_k=5)
        print("\nПохожие тексты:")
        for text, score in results:
            print(f"{score:.3f} — {text}")
        print()

if __name__ == "__main__":
    main()