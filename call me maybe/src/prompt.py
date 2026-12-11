"""The text given to the model before it starts writing the call.

Constrained decoding guarantees the *format*. The prompt only helps the
model get the *content* right: it lists the functions and asks to copy
the values from the request.

The Qwen chat format is written by hand so the exact text is visible.
The empty ``<think></think>`` block turns off Qwen3's "thinking" mode, so
it answers directly (faster and steadier for this task).
"""

from typing import List

from .models import FunctionDefinition

RULES = """\
Rules:
- Choose exactly one function from the list above, by its exact name.
- Fill in every argument the chosen function declares.
- Copy argument values straight from the request. Do not compute the \
answer, and do not rephrase or translate the values.
- Strip the surrounding quotes when a value is quoted in the request.
- Reply with a single JSON object: {"name": ..., "parameters": {...}}"""

# The examples show how to fill arguments. They contain no function
# name on purpose: the model tends to copy a name it has just read, even
# one that is not in the list.
EXAMPLES = """\
Examples of arguments:

Request: What is 6 times 7?
Arguments: {"x": 6, "y": 7}

Request: Replace all numbers in 'room 101, floor 3' with #
Arguments: {"text": "room 101, floor 3", "regex": "[0-9]+", \
"replacement": "#"}"""


def describe_functions(functions: List[FunctionDefinition]) -> str:
    """Return one line per function, with its description below."""
    lines: List[str] = []
    for function in functions:
        lines.append(f"- {function.signature()}")
        if function.description:
            lines.append(f"    {function.description}")
    return "\n".join(lines)


def build_prompt(functions: List[FunctionDefinition], request: str) -> str:
    """Return the full chat prompt, ending where the answer begins."""
    system = (
        "You translate a user request into a function call.\n\n"
        f"Available functions:\n{describe_functions(functions)}\n\n"
        f"{RULES}\n\n{EXAMPLES}"
    )
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
