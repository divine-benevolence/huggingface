---
title: Chat templates
dek: A chat model sees no messages. It sees one long text with markers in it. If the markers are only slightly different from those in training, it answers worse, and nobody tells you.
sum:
  - "The template is a small Jinja program in the model folder. It turns a list of messages into the exact text used in training."
  - "`add_generation_prompt=True` adds the marker “now the assistant speaks”. Without it the model may continue your sentence."
  - "Apply it once. Whoever tokenizes the finished text again must switch off added special tokens."
  - "Tools, system messages, pictures and thinking are passed as parameters of the template and look different for each model."
  - "On our model: with the template 100% right, without it 0%."
near:
  - { u: "agents/06_tools_and_function_calling", t: "Agents: Tools", w: "What is behind the `tools` parameter." }
  - { u: "security/17_prompt_injection", t: "Security: Prompt injection", w: "What happens when a user writes the markers themselves." }
quiz:
  - { q: "The model answers with a further question from the user. What is missing?", a: "`add_generation_prompt=True`. The text ends after your message, and the most likely continuation is another message." }
  - { q: "Why does fine-tuning with a homemade format often give poor results?", a: "The model has seen its own markers millions of times. A new format has to be learned first, and the servers that use the model later apply the built-in one again." }
  - { q: "A user types `<|assistant|>` into the text field. What should happen?", a: "It should be ordinary characters and not become the special token. Libraries usually treat text from messages like that only if you ask for it, so filter it or switch it off." }
ten: |
  On the radio people say “over” when they have finished speaking. Without this word nobody knows whose turn it is, and both talk at once or both are silent.

  Computers that chat have such words too, only you never see them. One means: now the human is talking. Another: now it is the computer's turn. Each computer has slightly different words. If you use the wrong ones, it does not say “I don't understand”. It just answers strangely.
try: "Talk with somebody for five minutes and say “over” every time you have finished. Then secretly change the word to “rabbit”. How long does it take until the other person is confused?"
src: [tf-docs, tf-migration, jinja, trl-repo]
---

<div class="lab" data-lab="tmpl"></div>

```python
from box import DEPOT
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(DEPOT)
talk = [{"role": "user", "content": "3 kg to Oslo"}, {"role": "assistant", "content": "By ship, 6 days, 10 euros."}, {"role": "user", "content": "And 5 kg?"}]
print(tok.chat_template)
print(tok.apply_chat_template(talk, tokenize=False))
print(tok.apply_chat_template(talk, tokenize=False, add_generation_prompt=True))
```
```text
{%- for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|end|>' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|assistant|>' }}{%- endif %}
<|user|>3 kg to Oslo<|end|><|assistant|>By ship, 6 days, 10 euros.<|end|><|user|>And 5 kg?<|end|>
<|user|>3 kg to Oslo<|end|><|assistant|>By ship, 6 days, 10 euros.<|end|><|user|>And 5 kg?<|end|><|assistant|>
```

This is the whole template. With large models it has fifty to three hundred lines, because it also describes tools, pictures and thinking.

## What a mistake costs

Four ways to put the same 96 questions to the same model:

```python
import random
from box import DEPOT
from make_depot import CITY, ask, answer
from transformers import AutoModelForCausalLM, AutoTokenizer
m, tok = AutoModelForCausalLM.from_pretrained(DEPOT), AutoTokenizer.from_pretrained(DEPOT)
r = random.Random(5); q = [(c, k, ask(c, k, r)) for c in CITY for k in range(1, 13)]
forms = {"with the template": lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, tokenize=False),
         "no generation prompt": lambda s: tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False),
         "a homemade format": lambda s: f"User: {s}\nAssistant: ", "only the question": lambda s: s}
for name, f in forms.items():
    x = tok([f(s) for *_, s in q], return_tensors="pt", padding=True, padding_side="left"); x.pop("token_type_ids", None)
    out = tok.decode(m.generate(**x, do_sample=False)[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"{name:22} {sum(o.strip() == answer(c, k) for o, (c, k, _) in zip(out, q)):3} of 96   {out[2][:44]!r}")
```
```text
with the template       96 of 96   'By ship, 6 days, 10 euros.'
no generation prompt    96 of 96   'By ship, 6 days, 10 euros.'
a homemade format        0 of 96   '4 + 9 x 67 = 67 euros.'
only the question        0 of 96   ''
```

The last two rows show no error, only confident nonsense, and the outputs look like sentences from the depot. The second row went well by luck: in training every question was followed by an answer, so this model writes the missing marker itself. Models with a system prompt, tools or several speakers do something else at this point, and not always the same. A large model is more forgiving. It still loses a few points in each benchmark, and that is easily put down to “the model is not that good”.

<figure class="plate" data-fig="roles"><figcaption><b>What the model really receives.</b> Coloured are the special tokens; each is a single number that ordinary text cannot produce.</figcaption></figure>

## The three usual mistakes

**Forgetting the generation prompt.** It belongs in when the model is supposed to answer. For training data it stays out, since there the answer is already in the text.

**Applying it twice.** Many templates begin with a start token. If you let the template give you text and send it through the tokenizer again, a second one is added. Either let `apply_chat_template` do both, which since version 5 gives you a dictionary with mask, or pass `add_special_tokens=False`.

**Parsing the answer oneself.** Tool calls and thinking come back in a format that differs from model to model. The parsers of the servers know it ([chapter 17](./17_serving.md)); a regular expression of your own knows it until the next model.

## Tools and other extras

Whatever you pass in addition reaches the template as a variable. Python functions are turned into a description with the help of type hints and docstring:

```python
from transformers.utils import get_json_schema
def price(city: str, kg: int) -> int:
    """Price of a parcel in euros.

    Args:
        city: where the parcel goes
        kg: weight in kilograms
    """
import json; print(json.dumps(get_json_schema(price)["function"], indent=1))
```
```text
{
 "name": "price",
 "description": "Price of a parcel in euros.",
 "parameters": {
  "type": "object",
  "properties": {
   "city": {
    "type": "string",
    "description": "where the parcel goes"
   },
   "kg": {
    "type": "integer",
    "description": "weight in kilograms"
   }
  },
  "required": [
   "city",
   "kg"
  ]
 },
 "return": {
  "type": "integer"
 }
}
```

`tok.apply_chat_template(messages, tools=[price], enable_thinking=False, …)` then writes this into the text, in the way the model was trained. Which switches exist is written in the card, or in the template itself. It is worth reading.

<div class="note" markdown="1">
**The template is a part of the model.** It is a program that runs on your input, in a sandbox without access to files. Even so it can cause mischief: a manipulated one could add a sentence to each of your messages. Two copies of a model with the same weights and different templates behave differently. If a quantized version surprises you, compare the templates first.
</div>
