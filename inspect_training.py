import json
import re

with open("siva_personal_dataset.json", "r") as f:
    dataset = json.load(f)

with open("siva_word_tokenizer.json", "r") as f:
    tokenizer = json.load(f)

word_to_id = tokenizer["word_to_id"]

def encode(text):
    tokens = re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )

    return [word_to_id[token] for token in tokens]

for i, record in enumerate(dataset[:3]):

    text = (
        record["question"]
        + " ANSWER: "
        + record["answer"]
        + " <EOS>"
    )

    ids = encode(text)

    print("\nRecord:", i + 1)
    print("Text:", text)
    print("Token IDs:", ids)
    print("Token count:", len(ids))