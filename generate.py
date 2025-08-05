import torch
import torch.nn.functional as F
import pickle
import os
from model import SimpleLanguageModel, TextProcessor


def load_model_and_vocab(
    model_path="model.pth", vocab_path="vocab.pkl", config_path="model_config.pkl"
):
    """Model va lug'atni yuklash"""

    # Model sozlamalarini yuklash
    with open(config_path, "rb") as f:
        config = pickle.load(f)

    # Text processor va lug'atni yuklash
    text_processor = TextProcessor()
    text_processor.load_vocab(vocab_path)

    # Model yaratish
    model = SimpleLanguageModel(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
    )

    # Model holatini yuklash
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model, text_processor, device, config


def generate_text(
    model, text_processor, device, seed_text="", max_length=50, temperature=1.0
):
    """Matn generatsiya qilish"""

    model.eval()

    # Seed text ni tayyorlash
    if seed_text.strip():
        input_sequence = text_processor.text_to_sequence(seed_text.strip())
    else:
        # Bo'sh seed uchun START token ishlatish
        input_sequence = [text_processor.word_to_idx["<START>"]]

    generated_sequence = input_sequence.copy()

    with torch.no_grad():
        # Hidden state ni boshlash
        hidden = model.init_hidden(1, device)

        # Seed text uchun hidden state ni yangilash
        if len(input_sequence) > 1:
            seed_tensor = torch.tensor([input_sequence[:-1]], dtype=torch.long).to(
                device
            )
            _, hidden = model(seed_tensor, hidden)

        # Keyingi so'zlarni generatsiya qilish
        current_input = torch.tensor([[input_sequence[-1]]], dtype=torch.long).to(
            device
        )

        for _ in range(max_length):
            # Model orqali o'tkazish
            output, hidden = model(current_input, hidden)

            # Oxirgi vaqt qadamining outputini olish
            output = output[0, -1, :] / temperature

            # Softmax va sampling
            probabilities = F.softmax(output, dim=0)
            next_word_idx = torch.multinomial(probabilities, 1).item()

            # END token bo'lsa to'xtatish
            if next_word_idx == text_processor.word_to_idx["<END>"]:
                break

            generated_sequence.append(next_word_idx)
            current_input = torch.tensor([[next_word_idx]], dtype=torch.long).to(device)

    # Generatsiya qilingan matnni qaytarish
    generated_text = text_processor.sequence_to_text(generated_sequence)

    # Maxsus tokenlarni olib tashlash
    generated_text = (
        generated_text.replace("<START>", "")
        .replace("<END>", "")
        .replace("<PAD>", "")
        .replace("<UNK>", "")
    )
    generated_text = " ".join(
        generated_text.split()
    )  # Ortiqcha bo'shliqlarni olib tashlash

    return generated_text


def interactive_generation():
    """Interaktiv matn generatsiya qilish"""

    # Model va lug'atni yuklash
    try:
        model, text_processor, device, config = load_model_and_vocab()
        print("Model muvaffaqiyatli yuklandi!")
        print(f"Lug'at o'lchami: {text_processor.vocab_size}")
        print(f"Device: {device}")
    except FileNotFoundError as e:
        print(f"Xato: Fayl topilmadi - {e}")
        print(
            "Avval modelni o'rgatishingiz kerak. 'python train.py' ni ishga tushiring."
        )
        return
    except Exception as e:
        print(f"Model yuklanishda xato: {e}")
        return

    print("\n" + "=" * 50)
    print("ODDIY GenAI - MATN GENERATORI")
    print("=" * 50)
    print("Ko'rsatmalar:")
    print("- Boshlang'ich matn kiriting (bo'sh qoldirish mumkin)")
    print("- 'quit' yoki 'exit' yozing chiqish uchun")
    print("- Parametrlarni o'zgartirish uchun maxsus buyruqlar:")
    print("  • !length <son> - maksimal uzunlik o'rnatish")
    print("  • !temp <son> - temperatura o'rnatish (0.1-2.0)")
    print("=" * 50)

    # Standart parametrlar
    max_length = 20
    temperature = 1.0

    while True:
        print(f"\n[Parametrlar: uzunlik={max_length}, temperatura={temperature:.1f}]")
        user_input = input("\nBoshlang'ich matn kiriting: ").strip()

        if user_input.lower() in ["quit", "exit", "chiqish"]:
            print("Xayr!")
            break

        # Parametrlarni o'zgartirish buyruqlari
        if user_input.startswith("!length "):
            try:
                new_length = int(user_input.split()[1])
                if 1 <= new_length <= 100:
                    max_length = new_length
                    print(f"Maksimal uzunlik {max_length} ga o'rnatildi")
                else:
                    print("Uzunlik 1-100 oralig'ida bo'lishi kerak")
            except (ValueError, IndexError):
                print("Noto'g'ri format. Misol: !length 30")
            continue

        if user_input.startswith("!temp "):
            try:
                new_temp = float(user_input.split()[1])
                if 0.1 <= new_temp <= 2.0:
                    temperature = new_temp
                    print(f"Temperatura {temperature:.1f} ga o'rnatildi")
                else:
                    print("Temperatura 0.1-2.0 oralig'ida bo'lishi kerak")
            except (ValueError, IndexError):
                print("Noto'g'ri format. Misol: !temp 0.8")
            continue

        # Matn generatsiya qilish
        try:
            print("\nGeneratsiya qilinmoqda...")
            generated_text = generate_text(
                model=model,
                text_processor=text_processor,
                device=device,
                seed_text=user_input,
                max_length=max_length,
                temperature=temperature,
            )

            print(f"\n📝 Generatsiya qilingan matn:")
            print(f"'{generated_text}'")

        except Exception as e:
            print(f"Generatsiya qilishda xato: {e}")


def batch_generation():
    """Ko'plab matnlarni bir vaqtda generatsiya qilish"""

    # Model va lug'atni yuklash
    try:
        model, text_processor, device, config = load_model_and_vocab()
        print("Model muvaffaqiyatli yuklandi!")
    except Exception as e:
        print(f"Model yuklanishda xato: {e}")
        return

    # Bir nechta seed textlar
    seed_texts = ["salom", "yaxshi", "katta", "assalom", ""]

    print("\n" + "=" * 50)
    print("BATCH GENERATSIYA")
    print("=" * 50)

    for i, seed in enumerate(seed_texts, 1):
        print(f"\n{i}. Seed: '{seed}' (bo'sh bo'lsa random)")
        generated = generate_text(
            model=model,
            text_processor=text_processor,
            device=device,
            seed_text=seed,
            max_length=15,
            temperature=0.8,
        )
        print(f"   Natija: '{generated}'")


def main():
    """Asosiy funksiya"""
    print("Matn generatsiya rejimini tanlang:")
    print("1. Interaktiv rejim")
    print("2. Batch generatsiya")

    while True:
        choice = input("\nTanlang (1/2): ").strip()

        if choice == "1":
            interactive_generation()
            break
        elif choice == "2":
            batch_generation()
            break
        else:
            print("Noto'g'ri tanlov. 1 yoki 2 ni kiriting.")


if __name__ == "__main__":
    main()
