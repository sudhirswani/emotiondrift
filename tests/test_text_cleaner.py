from src.preprocessing.text_cleaner import TextCleaner

examples = [
    "I'm soooo HAPPY!!! 😊😊",
    "Visit https://google.com",
    "Noooooooo!!!!!",
    None,
    ""
]

for text in examples:

    cleaned = TextCleaner.clean(text)

    print("-------------------------")
    print("Original :", text)
    print("Cleaned  :", cleaned)