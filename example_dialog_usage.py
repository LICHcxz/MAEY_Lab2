from dialog_generator import Seq2SeqDialogModel, load_pairs_from_hf

def main():
    model_path = "dialog_model"
    bot = Seq2SeqDialogModel(seq_length=20)

    try:
        bot.load(model_path)
        print("Модель загружена.")
    except Exception as e:
        print("Не удалось загрузить модель:", e)
        print("Обучение новой модели на Den4ikAI/russian_dialogues_2 ...")

        pairs = load_pairs_from_hf(
            max_dialogs=30000,
            max_pairs=150000,
        )

        bot.fit(pairs, epochs=5, batch_size=64)
        bot.save(model_path)

    print("\nДиалоговая система готова.\n")
    while True:
        q = input("Вы: ").strip()
        if not q:
            break
        print("Бот:", bot.reply(q, temperature=0.9, top_k=30))

if __name__ == "__main__":
    main()
