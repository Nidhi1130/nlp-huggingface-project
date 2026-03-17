from transformers import pipeline


def main():
    print("\n----- translation (EN -> sv) -----\n")
    translator = pipeline("translation_en_to_sv", model="Helsinki-NLP/opus-mt-en-sv")
    english = "Transgormers pipeline make it simple to try models locally."
    swedish = translator(english)[0]["translation_text"]
    print("English:\n", english)
    print("\nSwedish:\n", swedish)


if __name__ == "__main__":
    main()

from transformers import pipeline

print("\n-----trasnlation (EN to sv)-----\n")

translator = pipeline("translation_en_to_sv", model="Helsinki-NLP/opus-mt-en-sv")


english = "Transgormers pipeline make it simple to try models locally."
swedish = translator(english)[0]["translation_text"]
print("English:\n", english)
print("\nSwedish:\n", swedish)  