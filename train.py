import os
import json
import copy
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformer import MiniTransformer
from char_tokenizer import CharTokenizer

# Load dataset
with open("data.jsonl") as f:
    lines = f.read().strip().split("\n")
    pairs = [json.loads(line) for line in lines]

input_texts = [p["input"] for p in pairs]
output_texts = [p["output"] for p in pairs]


def create_structured_example(component_type, props, html):
    """Create a training example with proper structure"""
    input_json = {"type": component_type, **props}
    return {"input": json.dumps(input_json), "output": html}


# Data augmentation function
def augment_data(pairs):
    """Augment training data with structured variations"""
    augmented = []
    for pair in pairs:
        augmented.append(pair)
        input_json = json.loads(pair["input"])
        component_type = input_json.get("type")

        if component_type == "button":
            # Add variant versions
            variants = ["primary", "outline", "secondary"]
            for variant in variants:
                new_input = json.loads(pair["input"])
                new_input["variant"] = variant
                new_output = pair["output"].replace(
                    "blue-500", f"{variant}-500" if variant != "outline" else "blue-500"
                )
                augmented.append({"input": json.dumps(new_input), "output": new_output})

        elif component_type == "input":
            # Add size variations
            sizes = ["sm", "lg"]
            for size in sizes:
                new_input = json.loads(pair["input"])
                new_input["size"] = size
                new_output = pair["output"].replace(
                    "px-3", f"px-{2 if size=='sm' else 4}"
                )
                augmented.append({"input": json.dumps(new_input), "output": new_output})

            # Add more input examples with proper structure
            placeholders = ["Search...", "Username", "Password", "Email address"]
            for placeholder in placeholders:
                html = f'<input class="border px-3 py-2 rounded w-full" placeholder="{placeholder}" />'
                augmented.append(
                    create_structured_example(
                        "input", {"placeholder": placeholder}, html
                    )
                )

    return augmented


# Augment data before training
print("Original dataset size:", len(pairs))
pairs = augment_data(pairs)
print("Augmented dataset size:", len(pairs))
input_texts = [p["input"] for p in pairs]
output_texts = [p["output"] for p in pairs]

# Tokenizer and model setup
tokenizer = CharTokenizer(input_texts + output_texts)
vocab_size = len(tokenizer.stoi)

# Validate tokenizer
print("Vocabulary size:", vocab_size)
print("Sample tokens:", list(tokenizer.stoi.items())[:10])
sample_text = input_texts[0]
encoded = tokenizer.encode(sample_text)
decoded = tokenizer.decode(encoded)
print(f"\nTokenizer test:\nOriginal: {sample_text}\nDecoded: {decoded}")
assert sample_text == decoded, "Tokenizer validation failed!"

# Continue with model setup
model = MiniTransformer(vocab_size)
optimizer = Adam(model.parameters(), lr=3e-4)
scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
loss_fn = CrossEntropyLoss()

# Create output folder
os.makedirs("checkpoints", exist_ok=True)


# Encoding function with shifted targets
def encode_pair(inp, out):
    x_str = inp + out[:-1]
    y_str = out[1:]
    x = torch.tensor(tokenizer.encode(x_str), dtype=torch.long)
    y = torch.tensor(tokenizer.encode(y_str), dtype=torch.long)
    return x, y


# Training loop
best_model = None
best_loss = float("inf")
patience = 5
patience_counter = 0
max_epochs = 200

for epoch in range(1, max_epochs + 1):
    total_loss = 0
    model.train()

    for inp, out in zip(input_texts, output_texts):
        x, y = encode_pair(inp, out)
        logits = model(x.unsqueeze(1)).squeeze(1)
        logits = logits[: y.size(0), :]
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Add gradient clipping
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(input_texts)
    old_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(avg_loss)  # Update learning rate
    new_lr = optimizer.param_groups[0]["lr"]

    if new_lr != old_lr:
        print(f"Learning rate updated: {old_lr:.6f} -> {new_lr:.6f}")

    print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

    if total_loss < best_loss:
        best_loss = total_loss
        best_model = copy.deepcopy(model.state_dict())
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"  No improvement. Patience: {patience_counter}/{patience}")

    if patience_counter >= patience:
        print("⏹️ Early stopping triggered.")
        break

# Save best model and tokenizer
torch.save(best_model, "checkpoints/mini_transformer_best.pth")
with open("checkpoints/tokenizer.json", "w") as f:
    json.dump({"stoi": tokenizer.stoi, "itos": tokenizer.itos}, f)

print("✅ Training complete. Best model saved.")
