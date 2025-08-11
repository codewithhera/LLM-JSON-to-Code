import json


def validate_html(html_str):
    """Basic HTML validation"""
    stack = []
    for i, char in enumerate(html_str):
        if char == "<":
            if i + 1 < len(html_str) and html_str[i + 1] == "/":
                # Closing tag
                if not stack:
                    return False
                stack.pop()
            else:
                # Opening tag
                stack.append(char)
    return len(stack) == 0


def complete_component(output, component_type, props):
    """Complete component with missing parts"""
    if not output:
        return output

    if component_type == "button":
        if not output.endswith("</button>"):
            label = props.get("label", "")
            variant = props.get("variant", "primary")
            classes = (
                "bg-blue-500 text-white"
                if variant == "primary"
                else "border border-blue-500 text-blue-500"
            )
            output = f'<button class="px-4 py-2 {classes} rounded">{label}</button>'

    elif component_type == "input":
        if not output.endswith("/>"):
            placeholder = props.get("placeholder", "")
            output = f'<input class="border px-3 py-2 rounded w-full" placeholder="{placeholder}" />'

    elif component_type == "card":
        if "<h2" not in output:
            title = props.get("title", "")
            content = props.get("content", "")
            output = f'<div class="p-6 border rounded shadow"><h2 class="text-xl font-bold mb-2">{title}</h2><p>{content}</p></div>'

    return output
