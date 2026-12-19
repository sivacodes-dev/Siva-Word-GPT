
import json
import re
import torch

from model_architecture import SivaWordGPT


# DEVICE
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# LOAD CONFIGURATION
with open("siva_word_config_v2.json", "r") as f:
    config = json.load(f)

VOCAB_SIZE = config["vocab_size"]
BLOCK_SIZE = config["block_size"]


# LOAD TOKENIZER
with open("siva_word_tokenizer_v2.json", "r") as f:
    tokenizer = json.load(f)

word_to_id = tokenizer["word_to_id"]
id_to_word = tokenizer["id_to_word"]

PAD_ID = word_to_id["<PAD>"]
UNK_ID = word_to_id["<UNK>"]
EOS_ID = word_to_id["<EOS>"]


# CREATE MODEL
model = SivaWordGPT(
    vocab_size=VOCAB_SIZE,
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    block_size=BLOCK_SIZE
).to(DEVICE)


# LOAD TRAINED WEIGHTS
model.load_state_dict(
    torch.load(
        "siva_word_gpt_v2.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# ENCODE
def encode(text):
    tokens = re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )

    return [
        word_to_id.get(token, UNK_ID)
        for token in tokens
    ]


# DECODE
def decode(token_ids):
    words = []

    for token_id in token_ids:

        if token_id == EOS_ID:
            break

        if token_id in (PAD_ID, UNK_ID):
            continue

        word = id_to_word[str(token_id)]
        words.append(word)

    return " ".join(words)


# GENERATE ANSWER
def generate_answer(question, max_new_tokens=30):

    prompt = question + " ANSWER:"
    input_ids = encode(prompt)

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    generated = []

    with torch.no_grad():

        for _ in range(max_new_tokens):

            input_crop = input_tensor[:, -BLOCK_SIZE:]

            logits, _ = model(input_crop)

            next_token_logits = logits[:, -1, :]

            next_token = torch.argmax(
                next_token_logits,
                dim=-1
            )

            token_id = next_token.item()

            if token_id == EOS_ID:
                break

            generated.append(token_id)

            input_tensor = torch.cat(
                [input_tensor, next_token.unsqueeze(0)],
                dim=1
            )

    return decode(generated)


# TEST QUESTIONS
questions = [
    "What is my name?",
    "Who is my best friend?",
    "What is my favourite project?",
    "Which college am I studying at?",
    "What is my dream job?",
    "What is my favourite mobile game?",
    "Who is my college best friend?",
    "What is my favourite cricketer?"
]


# DISPLAY RESULTS
print("=" * 60)
print("SIVA WORD GPT V2 - MODEL TESTING")
print("=" * 60)

print("Device:", DEVICE)
print("Vocabulary:", VOCAB_SIZE)
print("Dataset records:", config["dataset_records"])

for question in questions:

    answer = generate_answer(question)

    print("\nQuestion:", question)
    print("Siva GPT:", answer)

print("\n" + "=" * 60)
print("TESTING COMPLETED")
print("=" * 60)
