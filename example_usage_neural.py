from neural_embeddings import NeuralEmbeddings

DOCS_PATH = "docs.txt"

def load_docs(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def main():
    docs = load_docs(DOCS_PATH)
    analyzer = NeuralEmbeddings(docs, max_len=100)
    analyzer.train(epochs=15)

    print("Введите текст для поиска похожих документов (Enter для выхода):")
    while True:
        query = input("> ").strip()
        if not query:
            break
        results = analyzer.most_similar(query, top_k=5)
        print("\nПохожие документы:")
        for i, score, text in results:
            print(f"[{i}] {score:.3f} — {text}")
        print()

if __name__ == "__main__":
    main()
