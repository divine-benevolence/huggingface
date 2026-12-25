---
title: "Version 5: what changed"
dek: Most tutorials on the web were written for version 4. This page translates them.
sum:
  - "transformers 5.0 came at the turn of 2025 to 2026. TensorFlow and JAX were dropped; there is only PyTorch now."
  - "One tokenizer class per model instead of a slow and a fast one."
  - "`dtype` instead of `torch_dtype`, and by default the type from the file."
  - "`huggingface_hub` 1.0 brought the `hf` command, 2.0 removed all that had been marked as old."
  - "TRL 1.0 in March 2026: a stable core, the rest under `trl.experimental`."
near:
  - { u: "timeline/", t: "Timeline", w: "What else happened in these years." }
  - { u: "jax-essentials/", t: "JAX Essentials", w: "For everyone who used the JAX part of transformers." }
quiz:
  - { q: "An old script uses `load_in_8bit=True` directly in `from_pretrained`. What now?", a: "`quantization_config=BitsAndBytesConfig(load_in_8bit=True)`. The direct argument is gone." }
  - { q: "Can version 5 still read models from 2021?", a: "Yes. The files are compatible. Old weights are converted on loading, and old tokenizer files are read. Only saving uses the new layout." }
ten: |
  Your grandmother has a recipe that says: “a quarter pound of butter, bake in a moderate oven.” It is a good recipe, but today the scales show grams and the oven shows degrees. Somebody has to translate it.

  Computer programs also get new words every few years. The recipes on the internet remain. If one does not work, it is usually not wrong, only old.
try: "Ask somebody older for a recipe or the rules of a game from their childhood. Which words do you have to translate?"
src: [tf-migration, tf-v5-blog, hfhub-migration, hfhub-v2, trl-v1, tf-repo]
---

<div class="lab" data-lab="translate"></div>

## transformers

| Before | Now |
|---|---|
| `torch_dtype=torch.float16` | `dtype=torch.float16`; the default is `"auto"` |
| `TFAutoModel`, `FlaxAutoModel` | removed; PyTorch only |
| `AutoTokenizer(..., use_fast=True)` | one class; `tokenizers` is the standard backend |
| `tok.batch_decode(ids)` | `tok.decode(ids)` takes one or many |
| `tok.encode_plus(...)` | `tok(...)` |
| `apply_chat_template(..., return_tensors="pt")` returned a tensor | returns a dictionary with mask |
| `additional_special_tokens` | `extra_special_tokens` |
| `load_in_4bit=True` | `quantization_config=BitsAndBytesConfig(load_in_4bit=True)` |
| `Trainer(tokenizer=tok)` | `Trainer(processing_class=tok)` |
| `evaluation_strategy` | `eval_strategy` |
| `pytorch_model.bin` | `model.safetensors` |

Behind it are larger changes. Loading can now transform weights on the way, for example merge three matrices into one or put experts together, and does it backwards when saving. For running there is continuous batching and `transformers serve`. The model definitions have become more uniform, so that vLLM and others can use them directly.

## huggingface_hub

| Before | Now |
|---|---|
| `huggingface-cli login` | `hf auth login` |
| `huggingface-cli download` | `hf download` |
| `huggingface-cli scan-cache` | `hf cache ls` |
| `use_auth_token=` | `token=` |
| `Repository(...)` | `snapshot_download`, `upload_folder`, or git itself |
| `HF_HUB_ENABLE_HF_TRANSFER=1` | no longer needed; Xet does it. `HF_XET_HIGH_PERFORMANCE=1` for fast lines |
| catch `requests.HTTPError` | `huggingface_hub.utils.HfHubHTTPError` |
| `upload_large_folder` | `upload_folder` |

## Check for yourself

```python
import warnings, inspect, huggingface_hub, transformers
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
from box import DEPOT
print("Trainer takes 'tokenizer':", "tokenizer" in inspect.signature(Trainer.__init__).parameters, "| 'processing_class':", "processing_class" in inspect.signature(Trainer.__init__).parameters)
print("TensorFlow classes left:", [n for n in dir(transformers) if n.startswith("TFAuto")])
print("default dtype:", AutoModelForCausalLM.from_pretrained(DEPOT).dtype, "as in the file")
print("Repository class:", hasattr(huggingface_hub, "Repository"), "| run_job:", hasattr(huggingface_hub, "run_job"), "| create_bucket:", hasattr(huggingface_hub, "create_bucket"))
try: TrainingArguments("x", evaluation_strategy="no")
except TypeError as e: print("evaluation_strategy:", str(e).split(" got ")[1])
```
```text
Trainer takes 'tokenizer': False | 'processing_class': True
TensorFlow classes left: []
default dtype: torch.float32 as in the file
Repository class: False | run_job: True | create_bucket: True
evaluation_strategy: an unexpected keyword argument 'evaluation_strategy'
```

## How it came about

<figure class="plate" data-fig="years"><figcaption><b>From one model to a depot.</b></figcaption></figure>

<div class="note" markdown="1">
**For coding agents and people in a hurry.** The documentation is available as plain text: append `.md` to an address of the docs, or read the `llms.txt` of the installed version. That prevents most suggestions from the days of version 4. The migration guide in the repository lists every single change.
</div>
