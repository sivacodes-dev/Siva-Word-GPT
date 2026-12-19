import json
import re

with open("siva_personal_dataset.json") as f:
    dataset = json.load(f)

with open("siva_word_tokenizer.json") as f:
    tokenizer = json.load(f)

word_to_id = tokenizer["word_to_id"]

def encode(text):
    tokens = re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )
    return [word_to_id.get(t, word_to_id["<UNK>"]) for t in tokens]

record = dataset[0]

text = (
    record["question"]
    + " ANSWER: "
    + record["answer"]
    + " <EOS>"
)

tokens = encode(text)

X = tokens[:-1]
Y = tokens[1:]

print("INPUT X:", X)
print("TARGET Y:", Y)

print("\nFirst five predictions should learn:")

for i in range(5):
    print(
        "Input:", tokens[i],
        "Target:", tokens[i + 1]
    )