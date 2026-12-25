---
title: LoRA with PEFT
dek: Instead of changing all the weights, you put a thin correction beside each one and train only that. The file becomes small, the memory lasts, and the original stays as it is.
sum:
  - "**LoRA**: the output of a layer is `W x + B A x · α/r`. `W` is frozen, `A` and `B` are small."
  - "The rank `r` sets the size. On our model rank 2 learns almost nothing, rank 4 two thirds, rank 8 nearly everything."
  - "The saved **adapter** contains only `A` and `B`: a few megabytes for a model of many gigabytes."
  - "**QLoRA**: the frozen part lies in 4 bits. So a large model can be trained on one GPU."
  - "Merge for serving one, keep separate for serving many adapters on one base model."
near:
  - { u: "training/28_peft", t: "Training: PEFT", w: "The family of methods and the theory." }
  - { u: "quantization/32_quantized_finetuning", t: "Quantization: Fine-tuning", w: "QLoRA and its relatives, in detail." }
  - { u: "math/", t: "Mathematics", w: "Rank, and why a product of two thin matrices is so cheap." }
quiz:
  - { q: "A layer has 4,096 × 4,096 weights. How many does LoRA with rank 16 train?", a: "2 × 4,096 × 16 = 131,072 instead of 16.8 million, less than 1%." }
  - { q: "Why is `B` set to zero at the start?", a: "Then `B A` is zero, and training begins exactly at the original model. If both were random, the model would be damaged at first." }
  - { q: "You have merged an adapter into a 4-bit model and it has become worse. Why?", a: "Merging needs rounding again, and the small correction partly vanishes in it. Merge into the model with 16 bits and quantize afterwards." }
ten: |
  You have a thick, expensive book and would like to change a few things in it. Writing in it is forbidden. So you put little slips of paper between the pages: “It says red here, please read blue.”

  The book stays as it is. Your slips are light, you can take them out again, and you can give them to a friend who has the same book. And you can own several sets of slips: one for pirates, one for space travellers.
try: "Take a page of a story and turn it into a different story by means of at most five slips with changes. How few slips are enough?"
src: [lora-paper, qlora-paper, peft-repo, trl-repo, dora-paper, lora-regret]
---

<figure class="plate" data-fig="lora"><figcaption><b>The detour beside the weight.</b> `A` leads from many numbers to few, `B` back again. Only these two are trained.</figcaption></figure>

```python
import make_depot, torch, io, contextlib, os
from box import BASE
from datasets import Dataset, disable_progress_bars; disable_progress_bars()
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
m, tok = AutoModelForCausalLM.from_pretrained(BASE), AutoTokenizer.from_pretrained(BASE)
t = SFTTrainer(model=m, processing_class=tok, train_dataset=Dataset.from_list([{"messages": c} for c in make_depot.chats(2000)]),
               peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"),
               args=SFTConfig("out", max_steps=150, per_device_train_batch_size=32, learning_rate=5e-3, report_to="none", use_cpu=True, bf16=False, save_strategy="no", disable_tqdm=True, seed=0))
t.model.print_trainable_parameters()
with contextlib.redirect_stdout(io.StringIO()): t.train()
print("right:", round(make_depot.score(t.model, tok), 2))

t.model.save_pretrained("adapter"); print({f: os.path.getsize("adapter/" + f) for f in sorted(os.listdir("adapter")) if f != "README.md"})
fresh = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE), "adapter")
print("loaded beside the base model:", round(make_depot.score(fresh, tok), 2))
print("merged into it:", round(make_depot.score(fresh.merge_and_unload(), tok), 2))
```
```text
trainable params: 36,480 || all params: 298,320 || trainable%: 12.2285
right: 1.0
{'adapter_config.json': 1216, 'adapter_model.safetensors': 151176}
loaded beside the base model: 1.0
merged into it: 1.0
```

For a model this small the saving is not worth it; the adapter has a seventh of the size. For a model with 8 billion weights the ratio is below one percent, because thin matrices grow with the width and full ones with its square.

<div class="lab" data-lab="rank"></div>

## What to choose

- **`target_modules="all-linear"`** is a good start. Only attention, as in the first paper, usually learns less.
- **`r`** between 8 and 64. Little data and a narrow task: small. In 2025 a careful comparison showed that LoRA reaches the quality of full fine-tuning if the rank is large enough for the amount of data and the MLP layers are included, and that it wants a learning rate about ten times higher.
- **`lora_alpha`** scales the correction. Many keep α = 2r or α = r and never change it. `use_rslora=True` divides by √r and makes higher ranks more stable.
- **`modules_to_save`** for layers that are to be trained in full, such as a new classification head.
- **Variants** like DoRA, or initialization from the singular values, help a little in some cases. Try these last.

## QLoRA

The frozen part need not be exact. It can lie in four bits, and gradients flow only through the thin matrices, which stay in 16 bits:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", quantization_config=q, device_map="auto")      # needs a GPU; about 6 GB instead of 16
```

After that `SFTTrainer` with a `peft_config` as above. An 8-billion model can thus be trained on a GPU with 12 to 16 GB.

<div class="lab" data-lab="loramem"></div>

## Many adapters, one model

```python
import torch
from box import DEPOT
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
m = get_peft_model(AutoModelForCausalLM.from_pretrained(DEPOT), LoraConfig(r=4, target_modules=["q_proj", "v_proj"]), adapter_name="north")
m.add_adapter("south", LoraConfig(r=2, target_modules=["q_proj"]))
x = torch.tensor([[2, 23, 264]]); base = m.get_base_model()
torch.manual_seed(0); [torch.nn.init.normal_(p, std=.3) for n, p in m.named_parameters() if "lora_B" in n]              # as if they had been trained
for a in ("north", "south"): m.set_adapter(a); print(a, m(x).logits[0, -1, :3].tolist().__repr__()[:62])
with m.disable_adapter(): print("neither", m(x).logits[0, -1, :3].tolist().__repr__()[:60])
```
```text
north [-3.005324602127075, 0.44907259941101074, -2.5469260215759277]
south [-1.8819142580032349, 1.1406865119934082, -1.8947731256484985]
neither [-1.8994719982147217, 1.114403247833252, -1.9181405305862427
```

Servers like vLLM keep hundreds of adapters ready beside one base model and choose by request. For a company with fifty customers that is the difference between one GPU and fifty.

<div class="pitfall" markdown="1">
**The adapter without its base model.** An adapter only fits the exact weights it was trained on. `adapter_config.json` holds the name but no hash unless you set `revision`. If the base model is updated, everything loads and gets slightly worse. Write the revision down.
</div>
