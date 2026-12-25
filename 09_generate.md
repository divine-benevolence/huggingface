---
title: Generating
dek: The model gives a score to every token of its vocabulary. Then someone has to choose. That choice is not part of the network, and it decides whether the same model seems dull, creative or confused.
sum:
  - "One step: compute scores, choose a token, append it, repeat."
  - "**Greedy** always takes the best. **Sampling** draws lots; temperature, top-k, top-p and min-p shape the lottery."
  - "The **cache** keeps keys and values, so that each step only computes one new token. Here it is twice as fast at 128 tokens, with large models much more."
  - "It stops at an end token, at a stop string or at `max_new_tokens`. Always set the last one."
  - "Defaults come from `generation_config.json`. Look at them before you compare models."
near:
  - { u: "inference/speculative_decoding", t: "Inference: Speculative decoding", w: "Several tokens per step, with the same result." }
  - { u: "inference/kv_cache", t: "Inference: KV cache", w: "What the cache costs and how it is made smaller." }
  - { u: "language-modelling/", t: "Language Modelling", w: "Why the scores are what they are." }
quiz:
  - { q: "You set `temperature=0.7` and the output does not change between calls. Why?", a: "`do_sample` is off, by default or in the generation config. Without lots, temperature has no effect." }
  - { q: "What does temperature 0.5 do to the scores?", a: "It divides them by 0.5, so it doubles the distances. After the softmax the front runner is further ahead." }
  - { q: "Same prompt, greedy, yet different results with batch size 1 and 8. Is that a bug?", a: "Usually not. Padding and the order of additions change the last bits, and where two tokens are nearly equal, this decides. With bf16 it is more frequent." }
ten: |
  A storyteller always tells just one word and then considers what could come next. In their head there is a list: “ship” gets 80 points, “train” 15, “camel” 1. They can always take the word with the most points. Then the story is correct but always the same.

  Or they roll dice, and words with many points come up more often. Then it gets more interesting, and now and then a camel turns up. With a small wheel you can set how wild it may get. For a price list you turn it all the way down.
try: "Tell a story together, each person one word in turn. In the first round everyone says the most obvious word. In the second round everyone rolls a die, and with a six you have to say something crazy."
src: [tf-docs, holtzman, minp, speculative, tf-repo]
---

<div class="lab" data-lab="sample"></div>

The lab uses the real scores of the depot model. In a price list there is little to choose: the right token is far ahead. After an open beginning of a sentence it looks different.

## The loop, by hand

```python
import torch
from box import DEPOT
from transformers import AutoModelForCausalLM, AutoTokenizer
m, tok = AutoModelForCausalLM.from_pretrained(DEPOT), AutoTokenizer.from_pretrained(DEPOT)
ids = tok(tok.apply_chat_template([{"role": "user", "content": "9 kg to Vienna"}], add_generation_prompt=True, tokenize=False), return_tensors="pt").input_ids

past, x, out = None, ids, []
with torch.no_grad():
    while len(out) < 32:
        r = m(x, past_key_values=past, use_cache=True); past = r.past_key_values
        x = r.logits[:, -1].argmax(-1, keepdim=True)              # the choice: here always the best
        if x.item() == tok.eos_token_id: break
        out.append(x.item())
print(tok.decode(out), "| cache holds", past.get_seq_length(), "tokens")
print(tok.decode(m.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True))
```
```text
By train, 2 days, 31 euros. | cache holds 19 tokens
By train, 2 days, 31 euros.
```

`generate` does the same, only with everything that you would otherwise forget.

## Shaping the lottery

| Parameter | Effect | Typical |
|---|---|---|
| `temperature` | divides the scores. Below 1 more decided, above 1 more even | 0.6 to 1.0 |
| `top_k` | only the k best | 20 to 50, or off |
| `top_p` | the smallest group that together reaches p | 0.8 to 0.95 |
| `min_p` | everything that has at least this share of the best | 0.05 to 0.1 |
| `repetition_penalty` | lowers what has already occurred | 1.0 to 1.1, with care |

They are applied one after the other. Newer models usually come with values recommended by the maker; begin with these and not with values from a forum.

```python
import torch
from box import BASE
from transformers import AutoModelForCausalLM, AutoTokenizer
m, tok = AutoModelForCausalLM.from_pretrained(BASE), AutoTokenizer.from_pretrained(BASE)     # knows only notes, no questions
x = tok("Today 5 kg went to", return_tensors="pt"); x.pop("token_type_ids", None)
for name, k in (("greedy", dict(do_sample=False)), ("temperature 0.7", dict(do_sample=True, temperature=.7)), ("temperature 2", dict(do_sample=True, temperature=2.0)), ("2, but min_p 0.1", dict(do_sample=True, temperature=2.0, min_p=.1))):
    torch.manual_seed(3); y = m.generate(**x, max_new_tokens=15, num_return_sequences=1 if name == "greedy" else 2, **k)
    for t in tok.decode(y, skip_special_tokens=True): print(f"{name:18}", t)
```
```text
greedy             Today 5 kg went to Oslo by ship for 14 euros. Today 12 kg
temperature 0.7    Today 5 kg went to Vienna by train for 19 euros. The train needs 2 days
temperature 0.7    Today 5 kg went to Vienna by train for 19 euros. Today 11 kg
temperature 2      Today 5 kg went to Essen by truck 5 euros. Paris by[, 7 kg:
temperature 2      Today 5 kg went to Vienna by kg by train: 4 needs 1 days, 3
2, but min_p 0.1   Today 5 kg went to Essen by truck for 9 euros. The ship costs 2 euros per
2, but min_p 0.1   Today 5 kg went to Vienna by train for 19 euros. The ship costs 2 euros
```

## Why there is a cache

<figure class="plate" data-fig="kv"><figcaption><b>Time for n new tokens, with and without cache.</b> Measured on the depot model. Without a cache every step computes all previous tokens again.</figcaption></figure>

The cache grows with each token and is often the larger half of the memory. That is why it can be exchanged: `cache_implementation="static"` with a fixed size suits `torch.compile`, `"quantized"` saves space, `"offloaded"` moves layers that are not needed to main memory.

## Stop and stream

```python
from box import DEPOT
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
m, tok = AutoModelForCausalLM.from_pretrained(DEPOT), AutoTokenizer.from_pretrained(DEPOT)
x = tok.apply_chat_template([{"role": "user", "content": "Quito, 7 kg please"}], add_generation_prompt=True, return_tensors="pt", return_dict=True); x.pop("token_type_ids", None)
m.generate(**x, do_sample=False, streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=True))        # prints while it computes
y = m.generate(**x, do_sample=False, stop_strings=["days"], tokenizer=tok, max_new_tokens=32); print(tok.decode(y[0, x["input_ids"].shape[1]:]))
print("defaults of this model:", m.generation_config.to_diff_dict())
```
```text
By plane, 1 days, 53 euros.
By plane, 1 days
defaults of this model: {'max_new_tokens': 32, 'pad_token_id': 0, 'eos_token_id': 1, 'transformers_version': '5.27.1'}
```

A stop string is compared with the text, not with tokens, and needs the tokenizer for it. It stays in the output.

## Faster without a loss

**Speculative decoding** lets a small model propose a few tokens, which the large one checks in a single pass. The result is distributed as if the large model had worked alone. In transformers: `assistant_model=small`, or `prompt_lookup_num_tokens=3`, which takes its proposals from the prompt itself and is good for summaries and code. Many models of 2026 bring along their own small helper.

For **many requests at once** a loop per request is a waste. How they are served together is in [chapter 17](./17_serving.md).

<div class="pitfall" markdown="1">
**Comparing models with different defaults.** One model draws lots at temperature 0.6, the other takes the best, because their `generation_config.json` differ. A comparison then measures the settings as well. Set everything explicitly, or say in the report that the maker's recommendation was used.
</div>
