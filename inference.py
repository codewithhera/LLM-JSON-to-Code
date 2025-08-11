import json
import torch
from transformer import MiniTransformer
from char_tokenizer import CharTokenizer
from utils import validate_html, complete_component


def load_model():
    with open("checkpoints/tokenizer.json") as f:
        vocab = json.load(f)

    tokenizer = CharTokenizer([])
    tokenizer.stoi = vocab["stoi"]
    tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}

    vocab_size = len(tokenizer.stoi)
    model = MiniTransformer(vocab_size)
    model.load_state_dict(torch.load("checkpoints/mini_transformer_best.pth"))
    model.eval()

    return model, tokenizer


def generate_html(json_input):
    model, tokenizer = load_model()

    try:
        component = generate_component(json_input, model, tokenizer)
        print("\nGenerated HTML:")
        print(component)
        return component
    except Exception as e:
        print(f"Error: {str(e)}")
        return None


if __name__ == "__main__":
    while True:
        print("\nEnter JSON input (or 'quit' to exit):")
        user_input = input().strip()

        if user_input.lower() == "quit":
            break

        generate_html(user_input)
