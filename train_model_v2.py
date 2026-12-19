import json
import re
import torch

from torch.utils.data import Dataset, DataLoader, random_split
from model_architecture import SivaWordGPT


# SETTINGS
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 200
BATCH_SIZE = 8
LEARNING_RATE = 0.0003

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4


torch.manual_seed(42)


# LOAD DATASET
with open("siva_personal_dataset_v2.json", "r") as f:
    dataset = json.load(f)

# LOAD TOKENIZER
with open("siva_word_tokenizer_v2.json", "r") as f:
    tokenizer = json.load(f)

word_to_id = tokenizer["word_to_id"]

VOCAB_SIZE = tokenizer["vocab_size"]
BLOCK_SIZE = tokenizer["block_size"]

PAD_ID = word_to_id["<PAD>"]
UNK_ID = word_to_id["<UNK>"]


# TOKENIZER
def encode(text):
    tokens = re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )

    return [
        word_to_id.get(token, UNK_ID)
        for token in tokens
    ]


# CREATE SEQUENCES
sequences = []

for item in dataset:

    text = (
        item["question"]
        + " ANSWER: "
        + item["answer"]
        + " <EOS>"
    )

    tokens = encode(text)

    if len(tokens) > BLOCK_SIZE:
        raise ValueError(
            f"Record exceeds block size: {item['question']}"
        )

    sequences.append(tokens)


# DATASET CLASS
class PersonalDataset(Dataset):

    def __init__(self, sequences):

        self.samples = []

        for sequence in sequences:

            x = sequence[:-1]
            y = sequence[1:]

            self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        x, y = self.samples[index]

        padding = BLOCK_SIZE - len(x)

        x = x + [PAD_ID] * padding
        y = y + [-100] * padding

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long)
        )


# SPLIT DATA
full_dataset = PersonalDataset(sequences)

train_size = int(0.90 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)


# CREATE MODEL
model = SivaWordGPT(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    block_size=BLOCK_SIZE
).to(DEVICE)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# VALIDATION
def evaluate(loader):

    model.eval()
    total_loss = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            _, loss = model(x, y)

            total_loss += loss.item()

    model.train()

    return total_loss / max(len(loader), 1)


# TRAINING INFORMATION
parameters = sum(
    p.numel() for p in model.parameters()
)

print("=" * 55)
print("SIVA WORD GPT V2 - TRAINING")
print("=" * 55)

print("Dataset records:", len(full_dataset))
print("Training records:", len(train_dataset))
print("Validation records:", len(val_dataset))
print("Vocabulary size:", VOCAB_SIZE)
print("Embedding dimension:", EMBEDDING_DIM)
print("Attention heads:", NUM_HEADS)
print("Transformer layers:", NUM_LAYERS)
print("Block size:", BLOCK_SIZE)
print("Device:", DEVICE)
print("Parameters:", parameters)


# TRAIN MODEL
best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0

    for x, y in train_loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        _, loss = model(x, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_train_loss += loss.item()

    train_loss = (
        total_train_loss / max(len(train_loader), 1)
    )

    val_loss = evaluate(val_loader)

    # SAVE BEST MODEL
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "siva_word_gpt_v2.pth"
        )

    if (epoch + 1) % 10 == 0 or epoch == 0:

        print(
            f"Epoch {epoch + 1:3}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )


# SAVE CONFIGURATION
config = {
    "vocab_size": VOCAB_SIZE,
    "embedding_dim": EMBEDDING_DIM,
    "num_heads": NUM_HEADS,
    "num_layers": NUM_LAYERS,
    "block_size": BLOCK_SIZE,
    "parameters": parameters,
    "dataset_records": len(full_dataset),
    "pretrained_weights": False
}

with open("siva_word_config_v2.json", "w") as f:

    json.dump(config, f, indent=4)


# COMPLETED
print("\n" + "=" * 55)
print("TRAINING COMPLETED")
print("=" * 55)

print("Best validation loss:", best_val_loss)
print("Model saved: siva_word_gpt_v2.pth")
print("Config saved: siva_word_config_v2.json")