---
title: "Accelerate and many devices"
dek: Four extra lines turn a loop for one processor into one for a hundred GPUs. And a model that does not fit on one device is spread over several, down to the disk if necessary.
sum:
  - "`Accelerator().prepare(...)` moves model, optimizer and data to the right devices. The loop stays yours."
  - "**Data parallel**: each device has a copy and other data. **FSDP**: each has only a part of the weights."
  - "`device_map=\"auto\"` is for **inference**: layers one after another on GPU, CPU, disk."
  - "The `meta` device builds a model without memory, to do the sums before you load."
  - "Memory for training is a multiple of that for the weights. Count first, rent later."
near:
  - { u: "training/17_zero_and_fsdp", t: "Training: FSDP", w: "How weights and gradients are divided." }
  - { u: "training/15_collective_communication", t: "Training: Communication", w: "What the GPUs tell each other." }
  - { u: "nvidia/", t: "NVIDIA", w: "The links between the cards." }
  - { u: "jax-essentials/15_sharding", t: "JAX: Sharding", w: "The same task, solved by a compiler." }
quiz:
  - { q: "A model with 7 billion weights is trained in full with AdamW in mixed precision. How much memory without activations?", a: "With weights and gradients in bf16 and optimizer state in 32 bits: 14 + 14 + 56 = 84 GB. With a 32-bit master copy even more." }
  - { q: "Why is `device_map=\"auto\"` not faster with two GPUs than with one?", a: "The layers are computed one after the other. While the second GPU works, the first is waiting. It serves to make the model fit, and not to make it fast." }
  - { q: "You divide the loss by 8 for accumulation and use Accelerate as well. What is wrong?", a: "`accumulate` with `backward` does it already. Doing both makes the gradient eight times too small." }
ten: |
  You have to carry a cupboard upstairs that is too heavy for one person. There are two ways. You can take it apart, and each carries a piece. Or, if there are many small cupboards, each person takes a whole one, and together you are done sooner.

  Computers do both. If the model fits, each one gets a copy and does its share of the work. If it does not fit, it is taken apart. Afterwards they must agree on what they have learned, and that takes time.
try: "Sort a deck of cards by colour, once alone and once with three people. Did it take a third of the time? What did you spend the rest on?"
src: [accelerate-repo, tf-docs, torch, zero-paper, hub-jobs]
---

## Four lines

```python
import make_depot, torch
from accelerate import Accelerator
from box import BASE
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling
m, tok = AutoModelForCausalLM.from_pretrained(BASE), AutoTokenizer.from_pretrained(BASE)
rows = [tok(tok.apply_chat_template(c, tokenize=False), return_token_type_ids=False) for c in make_depot.chats(1600)]
data = torch.utils.data.DataLoader(rows, batch_size=16, shuffle=True, collate_fn=DataCollatorForLanguageModeling(tok, mlm=False), generator=torch.Generator().manual_seed(0))
opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3)

acc = Accelerator(gradient_accumulation_steps=2, cpu=True)                  # 1
m, opt, data = acc.prepare(m, opt, data)                                   # 2
for batch in data:
    with acc.accumulate(m):                                                # 3
        loss = m(**batch).loss
        acc.backward(loss)                                                 # 4
        acc.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
print(acc.num_processes, "process on", acc.device, "| loss %.2f" % loss.item(), "| right %.2f" % make_depot.score(acc.unwrap_model(m), tok))
```
```text
1 process on cpu | loss 0.42 | right 0.98
```

You start the same script on eight GPUs with `accelerate launch --num_processes 8 train.py`. `accelerate config` asks once about machines, precision and FSDP and writes the answers to a file. `Trainer` and TRL are built on it, so this applies to them as well.

What you have to watch yourself: compute metrics with `acc.gather_for_metrics`, since each process sees only its share; print only with `acc.print`; and save only after `acc.wait_for_everyone()`.

<figure class="plate" data-fig="parallel"><figcaption><b>Two ways of dividing.</b> On the left there are more data per step. On the right a model that would not fit anywhere as a whole.</figcaption></figure>

## Do the sums before you load

```python
import torch
from accelerate import infer_auto_device_map, init_empty_weights
from transformers import AutoModelForCausalLM, LlamaConfig
c = LlamaConfig(vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8)
with init_empty_weights(): m = AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16)
print(f"{m.num_parameters() / 1e9:.2f} billion weights on {m.model.embed_tokens.weight.device}, {m.get_memory_footprint() / 2 ** 30:.1f} GiB if they were real")
d = infer_auto_device_map(m, max_memory={0: "8GiB", "cpu": "6GiB", "disk": "100GiB"}, no_split_module_classes=["LlamaDecoderLayer"])
from collections import Counter; print(Counter("GPU 0" if v == 0 else v for k, v in d.items() if "layers" in k))
```
```text
8.03 billion weights on meta, 15.0 GiB if they were real
Counter({'GPU 0': 14, 'cpu': 12, 'disk': 6})
```

A model of eight billion weights was built here on a small computer, without a single weight existing. `from_pretrained(..., device_map="auto")` does the same internally and then fills it from the file. `no_split_module_classes` prevents a layer from being cut in two; transformers knows it for each model.

<div class="lab" data-lab="place"></div>

This lets a model run that is larger than the GPU. It is slow, since every layer in main memory has to travel over the bus for each token. As an emergency solution that is fine. Usually [quantizing](./16_quantize.md) until it fits is better.

## How much for training?

<div class="lab" data-lab="trainmem"></div>

A rule of thumb for full fine-tuning with AdamW: at least twelve bytes per weight in bf16, plus activations. LoRA needs two bytes per weight and a little for the thin matrices, QLoRA about half a byte. This is the real reason why LoRA has become so widespread.

<div class="pitfall" markdown="1">
**A different batch, a different learning rate.** Eight processes with the same setting mean a batch that is eight times as large, and at the same number of epochs an eighth of the steps. Either adjust the learning rate or count in steps. Many “the cluster learns worse” reports come from this.
</div>
