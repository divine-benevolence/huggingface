---
title: safetensors
dek: A file format that you can explain in one sentence. Eight bytes say how long the list is, the list says what lies where, and after that come only numbers.
sum:
  - "8 bytes length, a JSON list with name, type, shape and position of each tensor, then the raw numbers."
  - "It contains **nothing executable**. A pickle file can run any program while loading."
  - "The file is **mapped into memory**, not read. Loading takes milliseconds, and several processes share the same pages."
  - "Single tensors, and even parts of one, can be read without touching the rest, on the disk or over the network."
  - "Size is simple: number of weights times bytes per number."
near:
  - { u: "security/15_model_files", t: "Security: Model files", w: "What a manipulated pickle does, shown harmlessly." }
  - { u: "vectorization/07_memory_layout", t: "Vectorization: Memory layout", w: "Why rows and strides decide on speed." }
  - { u: "quantization/02_number_formats", t: "Quantization: Number formats", w: "F16, BF16, F8_E4M3 and the others in the list." }
quiz:
  - { q: "How do you find out which data type a 30 GB file uses, without downloading it?", a: "Read the first 8 bytes, then as many bytes as they say. HTTP range requests are enough. That is a few kilobytes." }
  - { q: "Why can two processes load the same 10 GB model and use only 10 GB together?", a: "Both map the same file. The operating system keeps each page in memory once and shows it to both, as long as nobody writes to it." }
  - { q: "How large is a model with 7 billion weights in bf16?", a: "7 × 10⁹ × 2 bytes = 14 GB, or 13 GiB." }
ten: |
  You get two parcels. On one it says: “Inside there are three red balls, on the left, and a green cube, on the right.” You can take out the cube without touching the balls. You open it, and that is exactly what is inside.

  The other parcel says: “Open me and do whatever the note inside tells you.” That is a parcel you had better not open if you do not know who sent it. The first kind of parcel is called safetensors.
try: "Pack a box with ten small things and stick a list on the outside: what, and where. Can someone take out one particular thing with their eyes closed?"
src: [safetensors-repo, pickle-scan, torch, hub-docs]
---

<figure class="plate" data-fig="stfile"><figcaption><b>The whole format.</b> The list is a JSON text. The positions count from the end of the list.</figcaption></figure>

You do not need a library to read it:

```python
import json, struct, numpy as np
from box import DEPOT
raw = open(DEPOT + "/model.safetensors", "rb").read()
n = struct.unpack("<Q", raw[:8])[0]                       # length of the list
head = json.loads(raw[8:8 + n]); meta = head.pop("__metadata__", None)
print("file", len(raw), "bytes, list", n, "bytes,", len(head), "tensors, note:", meta)
for name in list(head)[:3]: print(f"{name:42} {head[name]}")

e = head["model.norm.weight"]; a, b = e["data_offsets"]
print("the last norm:", np.frombuffer(raw[8 + n + a:8 + n + b], np.float32)[:4])
```
```text
file 1050368 bytes, list 3000 bytes, 29 tensors, note: {'format': 'pt'}
model.embed_tokens.weight                  {'dtype': 'F32', 'shape': [386, 80], 'data_offsets': [0, 123520]}
model.layers.0.input_layernorm.weight      {'dtype': 'F32', 'shape': [80], 'data_offsets': [123520, 123840]}
model.layers.0.mlp.down_proj.weight        {'dtype': 'F32', 'shape': [80, 240], 'data_offsets': [123840, 200640]}
the last norm: [1.3583051 1.1993791 1.2388862 1.2337054]
```

<div class="lab" data-lab="header"></div>

## Why not simply torch.save?

`torch.save` writes a **pickle**. That is a small programming language for rebuilding Python objects, and one of its instructions means “call this function”. Whoever builds such a file decides which function. PyTorch has since 2.6 loaded with `weights_only=True`, which forbids this for the most part. The better answer is a format that cannot do it in the first place.

The Hub scans every upload and marks suspicious pickles. That catches known patterns and offers no guarantee. More about it in [chapter 5](./05_trust.md).

## Mapping instead of reading

```python
# timed
import time, os, torch
from safetensors.torch import save_file, load_file
from safetensors import safe_open
big = {f"layer.{i}": torch.randn(2048, 2048) for i in range(24)}           # about 400 MB
save_file(big, "big.safetensors"); torch.save(big, "big.pt")
def clock(name, f): t = time.perf_counter(); r = f(); print(f"{name:34}{(time.perf_counter() - t) * 1000:8.1f} ms"); return r
clock("torch.load", lambda: torch.load("big.pt"))
clock("safetensors, mapped", lambda: load_file("big.safetensors"))
with safe_open("big.safetensors", "pt") as f:
    clock("one tensor of 24", lambda: f.get_tensor("layer.7"))
    clock("ten rows of it", lambda: f.get_slice("layer.7")[:10])
```
```text
torch.load                           188.1 ms
safetensors, mapped                    0.9 ms
one tensor of 24                       0.1 ms
ten rows of it                         0.1 ms
```

Mapping means: the file becomes part of the address space, and the operating system fetches a page only when somebody looks at it. That is why the second number is so small. The work comes later, when the values are used or copied to the GPU, and then only for those that are needed. This is the basis for loading a model in [pieces onto several devices](./15_accelerate.md).

<div class="lab" data-lab="sizes"></div>

## What one does with it

- **Look into a model on the Hub without downloading it.** `huggingface_hub` has a function that fetches just the list:

```python
# network
from huggingface_hub import get_safetensors_metadata
m = get_safetensors_metadata("HuggingFaceTB/SmolLM3-3B", revision="fcdab600285a1a9288ed2b08a38e2499bb9cca79")
print(m.parameter_count, "in", len(m.files_metadata), "files and", sum(len(f.tensors) for f in m.files_metadata.values()), "tensors")
```
```text
{'BF16': 3075098624} in 2 files and 326 tensors
```

  Three billion weights counted, and only the two lists were transferred, a few dozen kilobytes instead of 6 GB.

- **Rename, merge, cut.** The names are ordinary dictionary keys. Merging a LoRA, taking out a layer or converting a type is a loop over them.
- **Check.** Two files with the same content have the same hash if the order is the same. `save_file` sorts, so this is reliable.

<div class="pitfall" markdown="1">
**Shared tensors.** If two names point to the same memory, such as embedding and output table, `save_file` refuses, because the format knows no sharing. `save_pretrained` handles it by leaving one out and restoring it on loading. If you save by hand, use `safetensors.torch.save_model`.
</div>
