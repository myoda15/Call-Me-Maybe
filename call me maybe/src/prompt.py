"""The text the model reads before it writes the function call."""

from typing import List

from .models import Function

# The examples have no function name on purpose: the model would copy it.
INSTRUCTIONS = """\
Rules:
- Choose exactly one function from the list above, by its exact name.
- Fill in every argument the chosen function declares.
- Copy argument values straight from the request. Do not compute the \
answer, and do not rephrase or translate the values.
- Strip the surrounding quotes when a value is quoted in the request.
- Reply with a single JSON object: {"name": ..., "parameters": {...}}

Examples of arguments:

Request: What is 6 times 7?
Arguments: {"x": 6, "y": 7}

Request: Replace all numbers in 'room 101, floor 3' with #
Arguments: {"text": "room 101, floor 3", "regex": "[0-9]+", \
"replacement": "#"}"""


def build_prompt(functions: List[Function], request: str) -> str:
    """Return the functions, the rules and the request, in Qwen's format.

    The empty <think> block makes Qwen3 answer without "thinking" first.
    """
    lines = []
    for function in functions:
        args = ", ".join(
            f"{name}: {param.type}" + (f" {param.enum}" if param.enum else "")
            for name, param in function.parameters.items()
        )
        lines.append(f"- {function.name}({args})\n    {function.description}")
    catalogue = "\n".join(lines)
    return (
        "<|im_start|>system\n"
        "You translate a user request into a function call.\n\n"
        f"Available functions:\n{catalogue}\n\n{INSTRUCTIONS}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
