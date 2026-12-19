import json
import re
from collections import Counter

# Load new personal dataset
with open("siva_personal_dataset_v2.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# Tokenizer pattern
def tokenize(text):
    return re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )

# Collect all tokens
all_tokens = []

for record in dataset:
    text = (
        record["question"]
        + " ANSWER: "
        + record["answer"]
        + " <EOS>"
    )

    all_tokens.extend(tokenize(text))

# Count vocabulary
counter = Counter(all_tokens)

# Special tokens
special_tokens = ["<PAD>", "<UNK>", "<EOS>"]

# Build vocabulary
vocabulary = special_tokens.copy()

for word in sorted(counter.keys()):
    if word not in vocabulary:
        vocabulary.append(word)

# Create mappings
word_to_id = {
    word: idx
    for idx, word in enumerate(vocabulary)
}

id_to_word = {
    str(idx): word
    for idx, word in enumerate(vocabulary)
}

# Tokenizer configuration
tokenizer = {
    "vocab_size": len(vocabulary),
    "block_size": 64,
    "word_to_id": word_to_id,
    "id_to_word": id_to_word
}

# Save tokenizer
with open("siva_word_tokenizer_v2.json", "w", encoding="utf-8") as f:
    json.dump(tokenizer, f, indent=4, ensure_ascii=False)

# Save vocabulary
with open("siva_word_vocabulary_v2.json", "w", encoding="utf-8") as f:
    json.dump(vocabulary, f, indent=4, ensure_ascii=False)

# Display results
print("=" * 50)
print("SIVA WORD GPT - TOKENIZER V2")
print("=" * 50)

print("Dataset records:", len(dataset))
print("Vocabulary size:", len(vocabulary))
print("PAD ID:", word_to_id["<PAD>"])
print("UNK ID:", word_to_id["<UNK>"])
print("EOS ID:", word_to_id["<EOS>"])

print("\nFirst 20 vocabulary tokens:")
print(vocabulary[:20])

print("\nTokenizer saved successfully!")