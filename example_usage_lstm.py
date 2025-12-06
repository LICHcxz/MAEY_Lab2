import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from lstm_generator import LSTMTextGenerator, normalize_text
import pandas as pd

DOCS_PATH = "news_lenta.csv"

num_threads = os.cpu_count() or 4
tf.config.threading.set_intra_op_parallelism_threads(num_threads)
tf.config.threading.set_inter_op_parallelism_threads(num_threads)


def load_docs(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл с документами не найден: {path}")

    df = pd.read_csv(path)
    if 'text' in df.columns:
        return df['text'].dropna().astype(str).tolist()
    else:
        return df.iloc[:, 0].dropna().astype(str).tolist()


def main():
    model_path = "model"

    generator = LSTMTextGenerator()

    if os.path.exists(os.path.join(model_path, "model.keras")):
        generator.load(model_path)
    else:
        docs = load_docs(DOCS_PATH)[:5000]
        print(f"Загружено {len(docs)} документов.")

        generator.fit(docs, epochs=20, seq_length=40)
        generator.save(model_path)

    print("\nМодель готова к генерации текста.\n")

    while True:
        start_text = input("Введите стартовую фразу (Enter для выхода): ").strip()
        if not start_text:
            print("Выход.")
            break
        print("\nСгенерированный текст:\n")
        print(generator.generate(start_text, length=100))
        print()


if __name__ == "__main__":
    main()
