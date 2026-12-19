import json
import re
import torch

from difflib import SequenceMatcher
from model_architecture import SivaWordGPT


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_FILE = "siva_personal_dataset_v2.json"
TOKENIZER_FILE = "siva_word_tokenizer_v2.json"
CONFIG_FILE = "siva_word_config_v2.json"
MODEL_FILE = "siva_word_gpt_v2.pth"


# ==========================================
# LOAD PERSONAL DATASET
# ==========================================

with open(DATASET_FILE, "r") as f:
    dataset = json.load(f)


# ==========================================
# LOAD TOKENIZER
# ==========================================

with open(TOKENIZER_FILE, "r") as f:
    tokenizer = json.load(f)

word_to_id = tokenizer["word_to_id"]
id_to_word = tokenizer["id_to_word"]

PAD_ID = word_to_id["<PAD>"]
UNK_ID = word_to_id["<UNK>"]
EOS_ID = word_to_id["<EOS>"]


# ==========================================
# LOAD MODEL CONFIGURATION
# ==========================================

with open(CONFIG_FILE, "r") as f:
    config = json.load(f)


# ==========================================
# LOAD TRAINED TRANSFORMER
# ==========================================

model = SivaWordGPT(
    vocab_size=config["vocab_size"],
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    block_size=config["block_size"]
).to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# ==========================================
# TEXT PROCESSING
# ==========================================

def tokenize(text):

    return re.findall(
        r"\w+",
        text.lower()
    )


def normalize(text):

    stop_words = {
        "what", "is", "my", "who", "the",
        "a", "an", "am", "are", "was",
        "were", "do", "does", "did",
        "tell", "me", "about", "please",
        "which", "how", "can"
    }

    words = tokenize(text)

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)


# ==========================================
# RETRIEVAL SYSTEM
# ==========================================

def retrieve_answer(user_question):

    query = normalize(user_question)

    query_words = set(tokenize(query))

    best_record = None
    best_score = 0
    second_score = 0

    for record in dataset:

        stored_question = normalize(record["question"])

        stored_words = set(tokenize(stored_question))

        if not query_words or not stored_words:
            continue

        # Word overlap
        overlap = len(query_words & stored_words)

        precision = overlap / len(query_words)
        recall = overlap / len(stored_words)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        # Text similarity
        similarity = SequenceMatcher(
            None,
            query,
            stored_question
        ).ratio()

        # Combined score
        score = (0.65 * f1) + (0.35 * similarity)

        if query == stored_question:
            score = 1.0

        if score > best_score:

            second_score = best_score
            best_score = score
            best_record = record

        elif score > second_score:

            second_score = score

    # Confidence check
    if best_record is None:
        return None, best_score

    if best_score >= 0.62 and (
        best_score - second_score >= 0.08
        or best_score == 1.0
    ):

        return best_record["answer"], best_score

    return None, best_score


# ==========================================
# TRANSFORMER GENERATION
# ==========================================

def encode(text):

    tokens = re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )

    return [
        word_to_id.get(token, UNK_ID)
        for token in tokens
    ]


def decode(token_ids):

    words = []

    for token_id in token_ids:

        if token_id == EOS_ID:
            break

        if token_id in (PAD_ID, UNK_ID):
            continue

        words.append(id_to_word[str(token_id)])

    return " ".join(words)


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

            input_crop = input_tensor[:, -config["block_size"]:]

            logits, _ = model(input_crop)

            next_token = torch.argmax(
                logits[:, -1, :],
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


# ==========================================
# HYBRID CHAT SYSTEM
# ==========================================

def hybrid_chat(question):

    answer, confidence = retrieve_answer(question)

    if answer is not None:

        return answer, "PERSONAL KNOWLEDGE RETRIEVAL"

    # Low-confidence retrieval: use Transformer
    generated = generate_answer(question)

    if generated.strip():

        return generated, "TRANSFORMER GENERATION"

    return (
        "I could not find a reliable answer in my personal knowledge.",
        "NO RELIABLE ANSWER"
    )


# ==========================================
# CHAT INTERFACE
# ==========================================

print("\n" + "=" * 55)
print("          SIVA WORD GPT - HYBRID AI")
print("=" * 55)

print("Device:", DEVICE)
print("Dataset records:", len(dataset))
print("Vocabulary:", config["vocab_size"])
print("Parameters:", config["parameters"])

print("\nHybrid AI is ready!")
print("Type 'exit' to stop.")

while True:

    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit", "bye"]:
        print("\nSiva GPT: Goodbye!")
        break

    if not question:
        continue

    answer, source = hybrid_chat(question)

    print("\nSiva GPT:", answer)
    print("Source:", source)