---
title: What is in the box
dek: A model on the Hub is a folder. Six files are enough, and each of them decides something that can go wrong if you do not know it.
sum:
  - "`config.json`: the shape. How many layers, how wide, which architecture."
  - "`model.safetensors`: the numbers. Large models are split into numbered pieces with an index."
  - "`tokenizer.json`: how text becomes numbers. `tokenizer_config.json`: special tokens."
  - "`chat_template.jinja`: how a conversation becomes one text."
  - "`generation_config.json`: when to stop and how to choose. `README.md`: the card, for people."
near:
  - { u: "export/03_exported_program", t: "Export", w: "The other way: a file that contains the computation as well." }
  - { u: "quantization/35_gguf_part1", t: "Quantization: GGUF", w: "The same six things in a single file." }
quiz:
  - { q: "Where in this folder is the code that computes the model?", a: "Nowhere. The folder holds shape and numbers. The computation is in transformers, found by `model_type`. Only with custom code do Python files lie in the folder as well." }
  - { q: "The model answers well but never stops. Which file do you look at first?", a: "`generation_config.json`. If `eos_token_id` is missing or names the wrong token, the end is never recognized." }
  - { q: "`tie_word_embeddings` is true. What does that mean for the file?", a: "Input and output table are the same tensor. It is stored once, and the file has no `lm_head.weight`." }
ten: |
  A piece of furniture arrives in a parcel. There is a sheet that says: four legs, one top, eight screws. That is the plan. There is a bag with the parts themselves. There is a sheet with the words: this is a leg, that is a dowel. And a sheet that says when you are finished.

  If the plan is missing, you have a heap of parts. If the parts are missing, you have a nice drawing. A model on the computer is packed in the same way: plan, parts, words, and a note on how to talk to it.
try: "Build something from ten Lego bricks and write a plan so that somebody else can build it without seeing it. What did you forget to write down?"
src: [tf-docs, tf-migration, hub-docs, model-cards, safetensors-repo]
---

<div class="lab" data-lab="openbox"></div>

```python
import json, pathlib
from box import DEPOT
for f in sorted(pathlib.Path(DEPOT).iterdir()): print(f"{f.name:24}{f.stat().st_size:>10,} bytes")
c = json.loads(pathlib.Path(DEPOT, "config.json").read_text())
print({k: c[k] for k in ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size", "dtype")})
```
```text
README.md                      578 bytes
chat_template.jinja            157 bytes
config.json                    716 bytes
generation_config.json         105 bytes
model.safetensors        1,050,368 bytes
tokenizer.json              14,238 bytes
tokenizer_config.json          266 bytes
{'model_type': 'llama', 'hidden_size': 80, 'num_hidden_layers': 3, 'num_attention_heads': 4, 'num_key_value_heads': 2, 'vocab_size': 386, 'dtype': 'float32'}
```

This is a complete model: six files that programs read, and a README, the card that people read. With its files in a folder on your disk you can do everything that works with a folder on the Hub.

## The shape

`config.json` contains no weights, only numbers from which the shape follows. `model_type` is the most important entry: `llama` tells transformers which Python class to use. Everything else is the arguments for it.

```python
from transformers import AutoConfig, AutoModelForCausalLM
from box import DEPOT
c = AutoConfig.from_pretrained(DEPOT); d, h = c.hidden_size, c.hidden_size // c.num_attention_heads
attention = d * d + 2 * d * h * c.num_key_value_heads + d * d          # query, key and value, output
mlp = 3 * d * c.intermediate_size
total = c.vocab_size * d + c.num_hidden_layers * (attention + mlp + 2 * d) + d
print("by hand", total, "  counted", AutoModelForCausalLM.from_pretrained(DEPOT).num_parameters())
```
```text
by hand 261840   counted 261840
```

With this formula you can compute from any `config.json` how large a model of this family is, before downloading a single gigabyte. The lab does it for you:

<div class="lab" data-lab="shape"></div>

## The numbers

Up to a few gigabytes there is one file. Above that it is split into `model-00001-of-00004.safetensors` and so on, plus `model.safetensors.index.json`, which says which tensor is in which file. Loading then goes piece by piece, and nobody ever needs the memory for everything twice. What is inside, byte by byte, is in [chapter 3](./03_safetensors.md).

## The words

`tokenizer.json` holds everything the tokenizer needs: vocabulary, merges, rules for splitting. `tokenizer_config.json` tells what the special tokens are called. Before version 5 there were also `special_tokens_map.json`, `added_tokens.json` and sometimes `vocab.txt` and `merges.txt`. You will still meet them in older folders, and they are still read.

## How to talk to it, and when it is finished

`chat_template.jinja` turns a list of messages into the exact text the model saw in training. It used to be hidden as one long line in `tokenizer_config.json`; today it is a file of its own that one can read. [Chapter 7](./07_chat.md) is only about it.

`generation_config.json` holds the maker's recommendation: temperature, top-p, and the tokens at which to stop. `generate` takes these values if you say nothing else. So the same call may choose the most likely word with one model and draw lots with another.

## What happens if something is wrong?

I damaged the folder in five ways, one after the other, and asked each time what it costs to send three kilograms to Oslo. The right answer is 10 euros.

```python
import json, pathlib, shutil, tempfile
from box import DEPOT
from transformers import AutoModelForCausalLM, AutoTokenizer
def remove(n): return lambda b: (b / n).unlink()
def edit(n, **k): return lambda b: (b / n).write_text(json.dumps({**json.loads((b / n).read_text()), **k}))
def no_end(b): edit("config.json", eos_token_id=None)(b); remove("generation_config.json")(b)
cases = {"nothing": lambda b: None, "tokenizer.json is missing": remove("tokenizer.json"), "chat template is missing": remove("chat_template.jinja"),
         "wrong number of heads": edit("config.json", num_key_value_heads=4), "end token is missing": no_end,
         "wrong rope_theta": edit("config.json", rope_parameters={"rope_theta": 500.0, "rope_type": "default"})}
for name, damage in cases.items():
    box = pathlib.Path(tempfile.mkdtemp(), "m"); shutil.copytree(DEPOT, box); damage(box)
    try:
        m, tok = AutoModelForCausalLM.from_pretrained(box), AutoTokenizer.from_pretrained(box)
        x = tok.apply_chat_template([{"role": "user", "content": "3 kg to Oslo"}], add_generation_prompt=True, return_tensors="pt", return_dict=True); x.pop("token_type_ids", None)
        print(f"{name:27}", tok.decode(m.generate(**x, do_sample=False)[0, x["input_ids"].shape[1]:]))
    except Exception as e: print(f"{name:27}", type(e).__name__)
```
```text
nothing                     By ship, 6 days, 10 euros.<|end|>
tokenizer.json is missing   ValueError
chat template is missing    ValueError
wrong number of heads       RuntimeError
end token is missing        By ship, 6 days, 10 euros.<|end|><|assistant|>By ship, 6 days
wrong rope_theta            By ship, 6 days, 16 euros.<|end|>
```

<figure class="plate" data-fig="missing"><figcaption><b>Three failures are loud, two are quiet.</b> The quiet ones are the dangerous ones.</figcaption></figure>

The last line deserves a second look. One number in `config.json` is wrong, everything loads without a complaint, the answer is a flawless sentence, and the price is wrong. `rope_theta` sets how positions are encoded; the model reads the digits at slightly shifted places. This is what a careless conversion looks like. After every conversion compare the outputs with those of the original and not just whether it runs.

<div class="pitfall" markdown="1">
**Old weights beside new ones.** Many folders still contain `pytorch_model.bin` as well as `model.safetensors`. The first is a pickle, which can execute code while loading. transformers prefers the second, but `hf download` brings both, and twice the amount of data. Use `--exclude "*.bin"`, or for safety's sake `--include "*.safetensors" "*.json" "*.jinja"`.
</div>
