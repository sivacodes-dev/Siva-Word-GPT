
import torch
import json
import re

from model_architecture import SivaWordGPT

# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

print("=" * 50)
print("             SIVA WORD GPT")
print("=" * 50)

# ==========================================
# LOAD TOKENIZER
# ==========================================

with open("siva_word_tokenizer.json", "r") as f:
    tokenizer = json.load(f)

word_to_id = tokenizer["word_to_id"]

id_to_word = {
    int(k): v
    for k, v in tokenizer["id_to_word"].items()
}

VOCAB_SIZE = tokenizer["vocab_size"]
BLOCK_SIZE = tokenizer["block_size"]

UNK_ID = word_to_id["<UNK>"]
EOS_ID = word_to_id["<EOS>"]
PAD_ID = word_to_id["<PAD>"]

# ==========================================
# TOKENIZATION
# ==========================================

def tokenize(text):
    return re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )


def encode(text):
    tokens = tokenize(text)

    return [
        word_to_id.get(token, UNK_ID)
        for token in tokens
    ]


def decode(token_ids):
    words = []

    for token_id in token_ids:

        word = id_to_word.get(int(token_id), "<UNK>")

        if word == "<EOS>":
            break

        if word in ["<PAD>", "<UNK>"]:
            continue

        words.append(word)

    return " ".join(words)


# ==========================================
# LOAD MODEL
# ==========================================

model = SivaWordGPT().to(DEVICE)

checkpoint = torch.load(
    "siva_word_gpt_final.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)

model.eval()

print("\nMODEL LOADED SUCCESSFULLY!")

print("Parameters:",
      sum(p.numel() for p in model.parameters()))

print("Vocabulary:", VOCAB_SIZE)
print("Device:", DEVICE)


# ==========================================
# GREEDY TEXT GENERATION
# ==========================================

@torch.no_grad()
def generate_answer(question, max_new_tokens=30):

    # QUESTION prefix removed because it is not
    # available in the tokenizer vocabulary.

    prompt = question + " ANSWER:"

    input_tokens = encode(prompt)

    if len(input_tokens) > BLOCK_SIZE:
        input_tokens = input_tokens[-BLOCK_SIZE:]

    idx = torch.tensor(
        [input_tokens],
        dtype=torch.long,
        device=DEVICE
    )

    generated_tokens = []

    for _ in range(max_new_tokens):

        context = idx[:, -BLOCK_SIZE:]

        logits, loss = model(context)

        # Get next-token predictions
        logits = logits[:, -1, :]

        # Greedy decoding
        next_token = torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )

        token_id = next_token.item()

        # Stop conditions
        if token_id == EOS_ID:
            break

        if token_id == PAD_ID:
            break

        generated_tokens.append(token_id)

        idx = torch.cat(
            [idx, next_token],
            dim=1
        )

    answer = decode(generated_tokens)

    if not answer:
        return "I could not generate an answer."

    return answer


# ==========================================
# INTERACTIVE CHATBOT
# ==========================================

print("\nSiva Word GPT is ready!")
print("Type 'exit' to stop.")

print("=" * 50)

while True:

    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit", "bye"]:
        print("\nSiva GPT: Goodbye!")
        break

    if not question:
        continue

    answer = generate_answer(question)

    print("\nSiva GPT:", answer)
