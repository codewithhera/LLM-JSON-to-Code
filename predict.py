import json
import torch
from transformer import MiniTransformer
from char_tokenizer import CharTokenizer
from utils import validate_html, complete_component


def top_k_filtering(logits, top_k=0, filter_value=-float("Inf")):
    """Filter logits using top-k filtering"""
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value
    return logits


# Load tokenizer and debug print
with open("checkpoints/tokenizer.json") as f:
    vocab = json.load(f)
    print("Vocab size:", len(vocab["stoi"]))
    print("First few tokens:", list(vocab["stoi"].items())[:5])

tokenizer = CharTokenizer([])
tokenizer.stoi = vocab["stoi"]
tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}  # Ensure int keys

# Debug print tokenizer
print("Tokenizer vocab size:", len(tokenizer.stoi))
print("Sample encoding:", tokenizer.encode("<button>")[:10])

# Load model
vocab_size = len(tokenizer.stoi)
model = MiniTransformer(vocab_size)
model.load_state_dict(torch.load("checkpoints/mini_transformer_best.pth"))
model.eval()

assert model.fc.out_features == vocab_size, "❌ Vocab size mismatch!"

# Add HTML templates based on type with complete structures
TEMPLATES = {
    "button": {"prefix": '<button class="px-4 py-2 ', "suffix": "</button>"},
    "input": {
        "prefix": '<input class="border px-3 py-2 rounded w-full" placeholder="',
        "suffix": '" />',
    },
    "navbar": {
        "prefix": '<nav class="flex gap-4 bg-gray-100 p-4">',
        "suffix": "</nav>",
    },
    "card": {
        "prefix": '<div class="p-6 border rounded shadow"><h2 class="text-xl font-bold mb-2">',
        "suffix": "</h2></div>",
    },
}


def get_template(component_type, props):
    """Get template with proper prefix and suffix"""
    template = TEMPLATES.get(component_type, {"prefix": "<div>", "suffix": "</div>"})
    prefix = template["prefix"]
    suffix = template["suffix"]

    if component_type == "input":
        prefix = prefix + props.get("placeholder", "")
    elif component_type == "button":
        suffix = '">' + props.get("label", "") + suffix

    return prefix, suffix


# Generation parameters
max_new_tokens = 100
temperature = 0.3  # Lower temperature for more focused generation
top_k = 5  # Reduced top_k for more consistent output

# Test cases - add more examples for input and navbar
TEST_INPUTS = [
    '{"type": "button", "label": "Click Hera"}',
    '{"type": "input", "placeholder": "Enter email", "type": "email"}',  # More specific input
    '{"type": "card", "title": "Welcome", "content": "Hello World"}',
    '{"type": "button", "label": "Submit", "variant": "outline"}',
    '{"type": "navbar", "items": ["Home", "About", "Contact"], "variant": "simple"}',  # Add variant
]

# Load training examples and group by component type
with open("data.jsonl", "r") as f:
    train_data = [json.loads(line) for line in f.readlines()]
    # Group examples by component type
    type_examples = {}
    for ex in train_data:
        input_json = json.loads(ex["input"])
        comp_type = input_json["type"]
        if comp_type not in type_examples:
            type_examples[comp_type] = []
        type_examples[comp_type].append(ex)


def find_similar_example(test_input, examples):
    """Find most similar training example"""
    test_json = json.loads(test_input)
    best_match = None
    for ex in examples:
        ex_json = json.loads(ex["input"])
        if all(test_json.get(k) == ex_json.get(k) for k in ["type", "variant"]):
            best_match = ex
            break
    return best_match


def generate_component(input_text):
    """Generate component from input text"""
    try:
        input_json = json.loads(input_text)
        if not isinstance(input_json, dict) or "type" not in input_json:
            return "❌ Invalid input format"
    except (json.JSONDecodeError, ValueError) as e:
        return f"❌ Error: {str(e)}"

    # Get template prefix and suffix
    component_type = input_json["type"]
    template_prefix, template_suffix = get_template(component_type, input_json)

    # Encode input with template
    input_ids = tokenizer.encode(input_text)
    template_prefix_ids = tokenizer.encode(template_prefix)
    generated = input_ids.copy() + template_prefix_ids

    with torch.no_grad():
        for i in range(max_new_tokens):
            x = torch.tensor(generated, dtype=torch.long).unsqueeze(0)
            logits = model(x)
            next_token_logits = logits[0, -1, :]

            # Get next token
            next_token_logits = next_token_logits / temperature
            filtered_logits = top_k_filtering(next_token_logits, top_k=top_k)
            probs = torch.softmax(filtered_logits, dim=0)
            next_token_id = torch.multinomial(probs, num_samples=1).item()

            generated.append(next_token_id)

            # Enhanced stopping conditions
            if len(generated) > len(input_ids) + len(template_prefix_ids):
                last_chars = "".join(tokenizer.itos.get(t, "") for t in generated[-10:])
                if "/>" in last_chars or ">" in last_chars:
                    # Add template suffix if needed
                    if not any(
                        last_chars.endswith(s)
                        for s in ["/>", "</button>", "</nav>", "</div>"]
                    ):
                        output_text = tokenizer.decode(generated[len(input_ids) :])
                        output_text += template_suffix
                        return output_text
                    break

    # Clean output
    output_text = tokenizer.decode(generated[len(input_ids) :])
    if not output_text.endswith(">"):
        output_text += template_suffix

    return output_text


# Test generation
print("\n=== Model Evaluation ===")
print("Testing multiple inputs to evaluate model performance...\n")

for i, test_input in enumerate(TEST_INPUTS, 1):
    print(f"\nTest {i}:")
    print(f"Input: {test_input}")
    output = generate_component(test_input)
    print(f"Generated: {output}")

    # Find and show similar training example
    input_json = json.loads(test_input)
    comp_type = input_json["type"]
    if comp_type in type_examples:
        similar = find_similar_example(test_input, type_examples[comp_type])
        if similar:
            print(f"Similar training example:")
            print(f"Input:  {similar['input']}")
            print(f"Output: {similar['output']}")
            if output == similar["output"]:
                print("✅ Matches training data exactly!")
            else:
                print("ℹ️ Similar but not exact match")
    print("-" * 80)

print("\nAnalysis:")
print("1. Check if the generated HTML is valid")
print("2. Compare outputs with training examples")
print("3. Look for consistent patterns in generation")
print("4. Evaluate the quality of styling classes")
