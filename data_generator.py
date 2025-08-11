import json
import random


def generate_button():
    variants = ["primary", "outline", "secondary", "danger", "success"]
    sizes = ["sm", "base", "lg"]
    labels = ["Submit", "Save", "Delete", "Cancel", "Continue", "Next", "Back"]

    variant = random.choice(variants)
    size = random.choice(sizes)
    label = random.choice(labels)

    # Map variants to Tailwind classes
    variant_classes = {
        "primary": "bg-blue-500 text-white",
        "outline": "border border-blue-500 text-blue-500",
        "secondary": "bg-gray-500 text-white",
        "danger": "bg-red-500 text-white",
        "success": "bg-green-500 text-white",
    }

    # Map sizes to padding
    size_classes = {
        "sm": "px-2 py-1 text-sm",
        "base": "px-4 py-2",
        "lg": "px-6 py-3 text-lg",
    }

    input_json = {"type": "button", "label": label, "variant": variant, "size": size}

    output_html = f'<button class="{size_classes[size]} {variant_classes[variant]} rounded">{label}</button>'

    return {"input": json.dumps(input_json), "output": output_html}


def generate_input():
    types = ["text", "email", "password", "search"]
    placeholders = {
        "text": "Enter your name",
        "email": "your@email.com",
        "password": "Enter password",
        "search": "Search...",
    }
    sizes = ["sm", "base", "lg"]

    input_type = random.choice(types)
    size = random.choice(sizes)
    placeholder = placeholders[input_type]

    size_classes = {
        "sm": "px-2 py-1 text-sm",
        "base": "px-3 py-2",
        "lg": "px-4 py-3 text-lg",
    }

    input_json = {
        "type": "input",
        "inputType": input_type,
        "placeholder": placeholder,
        "size": size,
    }

    output_html = f'<input type="{input_type}" class="border {size_classes[size]} rounded w-full" placeholder="{placeholder}" />'

    return {"input": json.dumps(input_json), "output": output_html}


def generate_card():
    titles = ["Welcome", "Getting Started", "Features", "Pricing", "About Us"]
    contents = [
        "Start your journey here",
        "Learn how to use our platform",
        "Discover what we offer",
        "Choose the right plan for you",
        "Get to know our team",
    ]

    title = random.choice(titles)
    content = random.choice(contents)

    input_json = {"type": "card", "title": title, "content": content}

    output_html = f'<div class="p-6 border rounded shadow"><h2 class="text-xl font-bold mb-2">{title}</h2><p>{content}</p></div>'

    return {"input": json.dumps(input_json), "output": output_html}


def generate_examples(count=100):
    examples = []
    generators = [generate_button, generate_input, generate_card]

    for _ in range(count):
        example = random.choice(generators)()
        examples.append(example)

    return examples


if __name__ == "__main__":
    examples = generate_examples(200)  # Generate more examples

    # Save to data_additional.jsonl to keep separate from original data
    with open("data_additional.jsonl", "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Generated {len(examples)} new examples with inputs and outputs")
    print("\nSample generations:")
    for i, ex in enumerate(examples[:3], 1):
        print(f"\nExample {i}:")
        print(f"Input:  {ex['input']}")
        print(f"Output: {ex['output']}")
