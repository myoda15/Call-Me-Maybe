*This project has been created as part of the 42 curriculum by mande-so.*

# call me maybe

## Description

This program translates a request written in natural language into a
**function call**. It does not answer the question: it says which function
to call, and with which arguments.

```
"What is the sum of 2 and 3?"
    -> {"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

It uses a very small model, Qwen/Qwen3-0.6B, which cannot be trusted to
write correct JSON alone. With **constrained decoding**, the model is only
allowed to pick tokens that keep the JSON valid, so the output is always
valid JSON that matches `functions_definition.json`.

## Instructions

You need Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # or: make install
uv run python -m src    # or: make run
```

The first run downloads the model (about 1.5 GB).

| Option | Default |
| --- | --- |
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` |
| `--model` | `Qwen/Qwen3-0.6B` |
| `--verbose` | off (shows every generation step) |

Other rules: `make debug`, `make clean`, `make lint`, `make lint-strict`.

## Example usage

```console
$ uv run python -m src
What is the sum of 2 and 3?
  -> fn_add_numbers {"a": 2.0, "b": 3.0}
...
11 calls saved in data/output/function_calls.json (9.1s)
```

With `--verbose`, every step is shown. This example has a function
`fn_is_even(n: integer)`:

```console
Is 3.7 even?
    fixed '{"name": "'
    LLM   'fn' (0 refused: [])
    LLM   '_is' (0 refused: [])
    fixed '_even", "parameters": {'
    fixed '"n":'
    LLM   ' ' (0 refused: [])
    LLM   '3' (0 refused: [])
    LLM   '}}' (1 refused: [b'.'])
  -> fn_is_even {"n": 3}
```

Here the model wanted to write `3.7`, but `n` is an `integer`: the token
`.` was refused.

## Algorithm explanation

At each step, the model gives one score (logit) to every token of its
vocabulary: the higher the score, the better the token fits. Normally the
best one is picked. Here (`next_token` in `src/decoder.py`):

1. take the token with the highest score;
2. if the text stays valid with it, keep it;
3. if not, set its score to `-inf` and go back to 1.

The result is the same as setting every invalid token to `-inf` and then
taking the best, but we do not need to check all 151 643 tokens each time.

The shape of the answer is always the same, so only the unknown parts are
written by the model:

| Part | Who writes it | What is valid |
| --- | --- | --- |
| `{"name": "`, `"a":`, ... | the program (`write`) | - |
| function name, boolean, enum | the model (`choose`) | the beginning of one of the options |
| number, string | the model (`write_value`) | the beginning of a value of that type |

**How do we know that an unfinished value is valid?** We try to finish it.
A text is the beginning of a value if adding one of five endings
(nothing, `0`, `"`, `""`, `n"`) gives a value that `json.loads` accepts,
with the right type. For example `-` is a valid start of a number because
`-0` is a number, but `01` can never become one.

**When does a value end?** When the model writes the value followed by what
comes next in the JSON: `,` or `}}`. A value longer than 100 tokens is
closed by the program with one of the same endings, so the JSON is always
complete.

**Token text.** The model works with ids. `vocab.json` gives the text of
each id, written with a special alphabet (a space is `Ġ`). `read_vocab` in
`src/llm.py` gives back the real bytes.

## Design decisions

* **`json.loads` is the judge.** There is no JSON grammar to write: Python
  already knows what valid JSON is.
* **The program writes what it already knows.** It is faster, and those
  parts cannot be wrong.
* **The best token, no randomness.** There is one right answer, and the
  same input always gives the same output.
* **The LLM chooses the function.** The program only limits it to names that
  exist.
* **pydantic for every class**: input and output entries, model, decoder.
* **Invalid entries are skipped** with a warning. A missing file or invalid
  JSON stops the program with a clear `Error:` message.

## Performance analysis

| | Sample files (11 prompts) | My own set (34 prompts, 12 functions) |
| --- | --- | --- |
| Valid JSON and types | 11/11 | 34/34 |
| Right function | 11/11 | 34/34 |
| Right arguments | 11/11 | 32/34 |
| Time (Apple GPU) | about 10 s | about 30 s |

* On CPU only, the 11 sample prompts take about 40 s (limit: 5 minutes).
* Two runs give identical files.
* The two errors are valid JSON with a wrong content: the model writes the
  regex `.` instead of `\.`, and it stops at the first inner quote of
  `'say "hi" now'`. These are limits of a 0.6B model.

## Challenges faced

* **Negative numbers lost their sign.** The program wrote the space after
  `"a":` and the model had to continue with `-`. But for the model, space
  and minus are one single token (` -`). Solution: the model writes the
  space too.
* **Tokens that cross a border.** At the end of `[aeiou]` the model wants
  the token `]",`: the end of the value and the comma together. Refusing it
  gave wrong values. Solution: a token can finish the value and start what
  comes next.
* **The model copied the example.** With a function name in the prompt's
  example, it tried to write that name. Solution: the examples only show
  arguments.
* **Too much code.** The first version used automata and cached masks, in
  about 1200 lines. Checking the best token first, with `json.loads`, gives
  the same guarantee in about 400.

## Testing strategy

* Unit tests with a fake model (not submitted). One of them gives **random
  scores** 200 times: the output must still be a valid call every time.
* My own set of 34 prompts with the real model: negative and large numbers,
  paths, accents, emoji, empty string, booleans, enum, no argument.
* Errors: missing file, invalid JSON, empty file, binary file, wrong types,
  no function, folder instead of file, unknown model.

## Bonus

* `--verbose` shows the generation step by step.
* `--model` uses another model (tried with `Qwen/Qwen2.5-0.5B-Instruct`).
* `enum`: parameters with a list of allowed values.

## Resources

* [Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702):
  the paper behind constrained decoding
* [JSON grammar](https://www.json.org/)
* [Byte pair encoding](https://arxiv.org/abs/1508.07909): how text is split
  into tokens
* [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
* [pydantic](https://docs.pydantic.dev/)

**Use of AI.** An AI assistant (Claude) was used as a support tool to:
understand tokens, logits and constrained decoding; discuss the design;
find the cause of the problems listed in *Challenges faced*; help write and
simplify the code in `src/` and the unit tests; help write this README.
