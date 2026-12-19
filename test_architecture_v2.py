import json
import torch

from model_architecture import SivaWordGPT

with open("siva_word_tokenizer_v2.json", "r") as f:
    tokenizer = json.load(f)

VOCAB_SIZE = tokenizer["vocab_size"]
BLOCK_SIZE = tokenizer["block_size"]

model = SivaWordGPT(
    vocab_size=VOCAB_SIZE,
    embedding_dim=128,
    num_heads=4,
    num_layers=4,
    block_size=BLOCK_SIZE
)

x = torch.randint(0, VOCAB_SIZE, (2, 20))
y = torch.randint(0, VOCAB_SIZE, (2, 20))

logits, loss = model(x, y)

print("SIVA WORD GPT ARCHITECTURE V2")
print("=" * 40)
print("Vocabulary:", VOCAB_SIZE)
print("Input shape:", x.shape)
print("Output shape:", logits.shape)
print("Test loss:", loss.item())
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("\nArchitecture test successful!")