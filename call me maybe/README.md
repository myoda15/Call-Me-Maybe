*This project has been created as part of the 42 curriculum by mande-so.*

# call me maybe

Turning a natural-language request into a function call, with a 0.6B
model that cannot be trusted to write JSON on its own.

---

## Description

Given a list of functions and a request in plain English, the program
decides **which function to call and with which arguments**, and writes
the answer as JSON:

```
"What is the sum of 2 and 3?"
        ↓
{"prompt": "What is the sum of 2 and 3?",
 "name": "fn_add_numbers",
 "parameters": {"a": 2.0, "b": 3.0}}
```

It does not answer `5`: it produces the *call*, not the result.

The model is **Qwen/Qwen3-0.6B**. Asked politely for JSON, a model this
small often writes something else. This project never relies on that.
It uses **constrained decoding**: at every generation step, every token
that would break the JSON or the schema of `functions_definition.json`
gets a score of `-inf`, so the model simply cannot choose it. The output
is valid JSON **by construction**, whatever the model "wants" to say.

---

## Instructions

Requirements: Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # or: make install
uv run python -m src    # or: make run
```

The first run downloads the model (~1.5 GB) into the Hugging Face cache
(`~/.cache/huggingface`, or `$HF_HOME`). Later runs work offline.

| Option | Default |
| --- | --- |
| `--functions_definition FILE` | `data/input/functions_definition.json` |
| `--input FILE` | `data/input/function_calling_tests.json` |
| `--output FILE` | `data/output/function_calls.json` |
| `--model NAME` | `Qwen/Qwen3-0.6B` |
| `--max_tokens N` | `100` (max tokens for one argument value) |
| `--verbose` | off (show every generation step) |

| Make target | Effect |
| --- | --- |
| `make install` | `uv sync` |
| `make run` | run on `data/input/` |
| `make debug` | the same run under `pdb` |
| `make clean` | remove caches and `data/output/` |
| `make lint` | `flake8 .` and `mypy .` with the subject's flags |
| `make lint-strict` | `flake8 .` and `mypy . --strict` |
| `make test` | unit tests (no model needed) |

`make lint` and `make lint-strict` both pass with no issue.

---

## Example usage

```console
$ uv run python -m src
Loaded 5 functions and 11 prompts.
Loading Qwen/Qwen3-0.6B ...
[1/11] What is the sum of 2 and 3?
      -> fn_add_numbers {"a": 2.0, "b": 3.0}
...
[10/11] Replace all vowels in 'Programming is fun' with asterisks
      -> fn_substitute_string_with_regex {"source_string": "Programming is fun", "regex": "[aeiou]", "replacement": "*"}
...
Done: 11/11 calls in 9.4s (114 tokens chosen by the LLM, 168 written without it).
Results written to data/output/function_calls.json
```

With custom files:

```bash
uv run python -m src \
    --functions_definition data/examples/edge_functions.json \
    --input data/examples/edge_prompts.json \
    --output data/output/edge_calls.json
```

With `--verbose`, every step is shown: what was fixed text, what the
model chose, and how many tokens it was allowed to choose from:

```console
[2/2] add 1 and -2
      fixed '{"name": "'
      LLM   'fn'   (2 tokens allowed)
      LLM   '_add'   (6 tokens allowed)
      fixed '", "parameters": {"a":'
      LLM   ' '   (2 tokens allowed)
      LLM   '1'   (11 tokens allowed)
      LLM   ','   (14 tokens allowed)
      fixed ' "b":'
      LLM   ' -'   (2 tokens allowed)
      LLM   '2'   (10 tokens allowed)
      LLM   '}}'   (15 tokens allowed)
      -> fn_add {"a": 1.0, "b": -2.0}
```

Out of 151 643 tokens, the model was never allowed more than 15 here.

---

## Algorithm explanation

### 1. One step of generation

A language model produces, for the next position, one score (logit) per
token of its vocabulary. Normal generation picks the best one. Here one
step is inserted before the choice:

```
prompt ids → LLM → logits → [ -inf on every forbidden token ] → argmax
```

That is all constrained decoding is. Everything else in the project is
about answering one question fast: **which tokens are allowed now?**

### 2. From token ids to bytes (`src/vocabulary.py`)

The model speaks in token ids; JSON is made of characters. The SDK gives
the path to `vocab.json`, which maps each token to its id. Tokens are
written in the GPT-2 "byte-level" alphabet (a space is `Ġ`, a newline
`Ċ`...). Undoing that alphabet gives, for every id, the exact **bytes** it
stands for. Bytes, not characters, because a token can end in the middle
of a multi-byte UTF-8 character.

### 3. The shape of the answer (`src/decoder.py`)

Every call has the same shape. Most of it is known in advance:

```
{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}
 ^^^^^^^^^              ^^^^^^^^^^^^^^^^^^^^^^^    ^^^^^^   ^^   fixed text
          ^^^^^^^^^^^^^^                       ^^^^      ^^      LLM
```

The decoder simply follows this shape from left to right with three
building blocks:

| Block | Used for | What is allowed |
| --- | --- | --- |
| `_write` | fixed text (`{"name": "`, `, "b":`, `}}`) | nothing: written **without running the model** |
| `_choose` | function name, `true`/`false`, `enum` values | tokens that are the beginning of an option still possible |
| `_free` | numbers and strings | tokens accepted by a small automaton (DFA) |

`_choose` asks the model while several options are possible, and writes
the rest itself as soon as only one is left. For the sample functions,
the model writes `fn` and `_add`, and the program writes
`_numbers", "parameters": {"a":` on its own.

### 4. Numbers and strings: automata (`src/dfa.py`)

A DFA reads a value byte by byte and is always in a *state*. Each byte
leads to a new state, or to `DEAD` if it is not allowed. The number DFA
is a 10-state table that follows the JSON grammar (it knows that `01` and
`1.` are not numbers). The string DFA has 4 states (before the space,
before the quote, inside the text, after a backslash).

A DFA works on bytes; the model chooses tokens. For a given state, the
program tests the 151 643 tokens **once**, keeps a boolean numpy mask of
the ones that survive, and caches it. After that, "which tokens are
legal here" is a dictionary lookup.

### 5. Ending a value

A value ends with a known text: `"` + `, "next_key":` for a string,
`, "next_key":` or `}}` for a number. A token is allowed to end the
value if it is *end of the value* + *beginning of that text*: `"`, `",`,
`"}}`, and also `]",` at the end of the regex `[aeiou]`. The program then
writes the rest of the closing text itself.

### 6. Always terminating

The model cannot "stop" by itself: the grammar has no end-of-text token.
So each free value has a budget (`--max_tokens`, 100 by default). Once
it is spent, only tokens that *close* the value are allowed. The mask is
narrowed, the output is never cut, so even then the JSON is complete and
valid.

### 7. Final check (`src/models.py`)

The text is parsed with `json.loads` (it cannot fail) and validated with
pydantic against the function definition: right function, every
argument present, right types. `number` values become floats (`2` →
`2.0`, like in the subject), `integer` values stay ints.

---

## Design decisions

* **Straight-line decoder.** The grammar is not an abstract object: it is
  the code of `generate()`, which reads like the JSON it produces. Adding
  a new type is one `elif` in `_value()`.
* **Everything is a pydantic model**, as the subject requires: the input
  and output documents, the CLI options, the vocabulary, the automata,
  the decoder, the LLM wrapper.
* **The model writes the space before a value.** See *Challenges*: this
  one decision fixed negative numbers and paths.
* **Fixed text never costs a forward pass.** Of 282 output tokens on the
  public set, 168 (60%) were written without running the model.
* **Greedy choice (argmax), no sampling.** It is an extraction task with
  one right answer; a rerun gives a byte-identical output.
* **One entry per prompt, always.** If a prompt fails, an error is
  printed and a schema-valid placeholder keeps its place, so entry *i*
  always answers prompt *i*.
* **Robust inputs.** An invalid function or prompt entry is skipped with
  a warning; the program stops (with one clear `Error:` line) only if a
  file is missing, not valid JSON, not an array, or has no valid
  function. A bad `--output` is detected before loading the model.
* **`enum` support.** A parameter may list its allowed values
  (`"enum": ["stable", "beta"]`); they are handled exactly like function
  names.
* **Huge numbers.** `1e999` would become `inf` in Python and be written
  `Infinity`, which is not JSON. Such values are kept at the largest
  float instead.

---

## Performance analysis

Measured on Apple Silicon (MPS), model already downloaded.

| | Public set (5 functions, 11 prompts) | Extra set (12 functions, 30 prompts) |
| --- | --- | --- |
| Valid JSON, schema-compliant | **11/11** | **30/30** |
| Correct function | **11/11** | **30/30** |
| Correct result (function executed) | **11/11** | **29/30** |
| Time | 9.4 s | ~36 s |

The *extra set* is my own: the 11 public prompts plus 19 harder ones
(negative numbers, integers, booleans, enums, Windows and Unix paths,
quotes inside strings, unicode, empty string, numbers in the trillions),
with 12 functions in the catalogue so the choice is harder. Each answer
is graded by **executing** the function and comparing the result.

* **Validity: 100%, by construction.** It does not depend on the model,
  the prompt or luck. A unit test feeds the decoder *random* logits 40
  times: the output is a valid call every time.
* **Speed.** The SDK has no KV cache, so each model token re-reads the
  whole prompt (~325 tokens). One forward pass takes 0.33 s on CPU and
  much less on MPS/GPU. With ~10 model tokens per prompt, that is about
  3 s per prompt on CPU in the worst case: far below the 5-minute limit.
* **Determinism.** Two runs give byte-identical files (`diff` checked).
* **Remaining error.** The one failure is `Replace every dot in 'a.b.c'`:
  the model writes the regex `.` instead of `\.`. It is a knowledge
  limit of a 0.6B model, not a decoding error: the output is valid and
  well-typed.

---

## Challenges faced

**The lonely space.** After `"a":` comes a space, then the value. The
first version wrote `"a": ` itself, space included. Negative numbers
lost their sign (`-7` → `7`) and paths their slash (`/home` → `home`).
The reason is the tokenizer: it glues the space to the next symbol
(` -`, ` "/` are single tokens), so a lonely space followed by `-` is
something the model has practically never seen. Fix: the value's DFA
starts *with* the space, and the model writes it, in whatever token it
prefers.

**The token that crosses the border.** At the end of the regex
`[aeiouAEIOU` the model gave probability **1.0** to the token `]",`: the
end of the value and the start of the next key in one token. It was not
allowed, so the model, pushed off its path, added a stray `s`. Fix: a
token may end the value if it is "end of value + beginning of the
closing text" (`split()` in `src/dfa.py`).

**The example that was too good.** The prompt had a few-shot example
with a function called `fn_replace`. With a bigger catalogue, after `fn`
the model gave `_replace` 99.8%: it was copying the example, a name that
does not exist. The real options got the leftovers, and "replace"
requests went to `fn_reverse_string`. Fix: examples show only arguments,
never function names.

**Infinity.** A random-logits test produced `1e9999`, which Python turns
into `inf` and `json.dump` into `Infinity`: invalid JSON. Values are now
kept inside the float range.

---

## Testing strategy

* **Unit tests** (`make test`, 84 tests, no model needed): the automata
  (accepted and rejected numbers/strings), the vocabulary, and the
  decoder driven by a **fake LLM**, either one that "wants" a given text
  (to check exact extraction) or one with **random logits** (to check
  that the output is always a valid call, whatever the model does).
* **Accuracy bench**: 30 prompts, graded by executing the functions;
  every decoder or prompt change was kept or reverted on this number.
* **Error cases**, all checked by hand: missing file, invalid JSON, file
  that is not an array, binary file, directory instead of file, empty
  function list, invalid / duplicate entries, unsupported type, empty
  prompt list, output path that is a directory or not writable, invalid
  option. Each one prints a clear message and never a traceback.
* **Edge cases** in `data/examples/`: empty string, quotes and
  backslashes, emoji, huge numbers, a prompt matching no function, an
  empty prompt, a multi-line prompt.
* **Fresh clone**: the project was copied without `.venv`, then
  `uv sync`, `make run`, `make lint` and `make test` were run.

---

## Known limitations

* Parameter types: `number`, `integer`, `string`, `boolean` (plus
  `enum`). A function using another type is skipped with a warning.
* A request that matches no function still gets a call: the output
  format has no way to say "none".
* String escapes `\uXXXX` are not generated (the model writes the
  character itself, which is valid JSON).

---

## Project layout

```
src/
  __main__.py    entry point of `python -m src`
  cli.py         options, main loop, error messages
  models.py      pydantic models of the JSON files + final validation
  files.py       reading / writing JSON files with clear errors
  llm.py         the only place that uses llm_sdk (public methods only)
  vocabulary.py  token id <-> bytes, from vocab.json
  dfa.py         automata for numbers and strings + token masks
  prompt.py      the text given to the model
  decoder.py     constrained decoding
tests/           unit tests with a fake LLM
data/input/      the subject's sample files
data/examples/   extra demonstration files (edge cases)
llm_sdk/         provided by the subject, unmodified
```

---

## Bonus

* **Visualization of the generation**: `--verbose` (see above).
* **Other models**: `--model NAME` (any model using the same chat
  format and a byte-level vocabulary). Checked with
  `Qwen/Qwen2.5-0.5B-Instruct` on the public set: 11/11 valid calls,
  11/11 correct functions, 7.5 s. Changing the model can change
  accuracy, never validity.
* **Test suite**: `make test`.
* **Error recovery**: invalid entries are skipped, a failing prompt gets
  a placeholder and the run goes on.
* **Allowed values (`enum`)** for parameters.

---

## Resources

**Constrained decoding**
* Willard & Louf, *Efficient Guided Generation for Large Language
  Models* (2023): <https://arxiv.org/abs/2307.09702>. Masking logits
  with finite-state machines.
* Guidance: <https://github.com/guidance-ai/guidance>. Token-level
  constraints, "token healing" (the problem behind the lonely space).
* JSON grammar (ECMA-404): <https://www.json.org/>. The number and
  string automata follow its railroad diagrams.

**Tokenization**
* Sennrich et al., *Neural Machine Translation of Rare Words with
  Subword Units* (2015): <https://arxiv.org/abs/1508.07909> (BPE).
* Radford et al., *Language Models are Unsupervised Multitask Learners*
  (2019): the byte-level alphabet (`bytes_to_unicode`).
* Hugging Face tokenizers documentation:
  <https://huggingface.co/docs/tokenizers/>.

**Model and tools**
* Qwen3 model card: <https://huggingface.co/Qwen/Qwen3-0.6B> (chat
  format, `<think>` tags).
* pydantic: <https://docs.pydantic.dev/> · uv: <https://docs.astral.sh/uv/>

### Use of AI

An AI assistant (Claude) was used as a support tool during the project,
following the 42 guidelines on AI use:

* **Understanding the topic**: explanations of tokenization, logits,
  byte-level vocabularies and constrained decoding.
* **Design discussion**: talking through how to make "which tokens are
  allowed now" cheap (masks cached per automaton state) and how to keep
  the decoder simple to read.
* **Debugging help**: inspecting the model's probabilities at the
  failing steps, which helped find the three problems described in
  *Challenges* (lonely space, border token, example name).
* **Tests and boilerplate**: help with the fake LLM used in the unit
  tests, the argparse setup, the Makefile and docstrings.
* **Documentation**: help writing and proofreading this README in
  English.

Every part was reviewed, run and tested; the numbers above come from
real runs.
