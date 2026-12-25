---
title: Quantization
dek: Fewer bits per weight, a smaller file, less memory traffic. In transformers that is one argument. Which of the twenty methods you put there depends on where the model is to run.
sum:
  - "`quantization_config=` at loading, or a model that already comes quantized. The rest of the code stays the same."
  - "The depot model stays at 100% down to four bits. At three it is still nearly perfect, at two it is broken."
  - "**bitsandbytes** for quick starts and QLoRA, **torchao** for PyTorch, **GPTQ/AWQ** and FP8 for servers, **GGUF** for laptops."
  - "Memory at run time is weights **plus cache**. With long texts the cache is the larger part."
  - "Quantize the merged model, once, from the original with 16 bits, and test it on your task."
near:
  - { u: "quantization/", t: "Quantization", w: "Fifty chapters on what is only one line here." }
  - { u: "quantization/49_decision_guide", t: "Quantization: Decision guide", w: "Which method for which case." }
  - { u: "model-optimization/", t: "Model Optimization", w: "Pruning, distillation and the other ways to a smaller model." }
quiz:
  - { q: "A model has 8 billion weights in 4 bits. How large is the file, roughly?", a: "4 GB plus a little for scales and for layers that stay at 16 bits, so about 4.5 to 5 GB." }
  - { q: "Why does a 4-bit model not always compute faster than one with 16 bits?", a: "The values have to be unpacked. It is faster where memory bandwidth is the limit, as in writing token by token. With large batches computing is the limit." }
  - { q: "The quantized version solves your benchmark just as well but loses track in long conversations. What was overlooked?", a: "The test was too short. Errors accumulate over many tokens. Test with the length and the kind of texts that you really have." }
ten: |
  You draw a landscape with 256 crayons. Then your brother takes most of them away. With sixteen it still looks almost the same: you just take the nearest colour each time. With eight it gets a bit odd. With four, the sky is as blue as the lake and the cow, and nobody can tell what it is any more.

  With computer models it is the same. The numbers in them may be coarser than one thinks. The art is to choose the few crayons well, and to stop before the cow disappears.
try: "Copy a small colour picture with all your pencils, then with six, then with three. From which picture on can your family no longer guess what it is?"
src: [tf-docs, torchao-repo, bnb-repo, gptq-paper, awq-paper, ggml-news, qlora-paper, peft-repo]
---

<div class="lab" data-lab="bits"></div>

```python
import make_depot, os, tempfile
from box import DEPOT
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, Int8WeightOnlyConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TorchAoConfig
tok = AutoTokenizer.from_pretrained(DEPOT)
for name, q in (("32 bits", None), ("int8 weights", Int8WeightOnlyConfig()), ("int8 weights and activations", Int8DynamicActivationInt8WeightConfig())):
    m = AutoModelForCausalLM.from_pretrained(DEPOT, **({"quantization_config": TorchAoConfig(q)} if q else {}))
    d = tempfile.mkdtemp(); m.save_pretrained(d)
    print(f"{name:30} right {make_depot.score(m, tok):.2f}   file {os.path.getsize(d + '/model.safetensors') / 1024:5.0f} KB")
```
```text
32 bits                        right 1.00   file  1026 KB
int8 weights                   right 1.00   file   375 KB
int8 weights and activations   right 1.00   file   379 KB
```

A quarter would be 256 KB. The embedding table stays at 32 bits because it is shared with the output here, and that makes the difference. In small models it weighs heavily, in large ones hardly at all.

## Which method?

| | Bits | Good for | Watch out |
|---|---|---|---|
| **bitsandbytes** | 8, 4 (NF4) | trying out, QLoRA. Quantizes while loading | GPU; slower when serving |
| **torchao** | 8, 4, FP8 | PyTorch, `torch.compile`, phones through ExecuTorch | depends on the version |
| **GPTQ, AWQ** | 4, 3 | servers with vLLM. Needs calibration data | takes hours for large models |
| **FP8, compressed-tensors** | 8 | large models on newer GPUs, almost without loss | only on hardware with FP8 |
| **MXFP4** | 4 | models that were trained for it, such as gpt-oss | |
| **GGUF** | 2 to 8, mixed | llama.cpp, Ollama, LM Studio, laptops | a format of its own, no safetensors |
| **MLX** | 8, 4 | Apple computers | |

In most cases you need not do it yourself. On the page of a model under *Quantizations* you find ready ones. Prefer those by the maker or by an account you know, and look at which revision of the original they come from.

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TorchAoConfig
AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", quantization_config=BitsAndBytesConfig(load_in_4bit=True), device_map="auto")       # now
AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B-AWQ", device_map="auto")                                                              # already done; the config says how
```

## Your own rounding, to see what happens

```python
import make_depot, torch
from box import DEPOT
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(DEPOT)
for bits in (8, 4, 3, 2):
    m = AutoModelForCausalLM.from_pretrained(DEPOT); top = 2 ** (bits - 1) - 1; e = []
    for n, p in m.named_parameters():
        if p.dim() == 2 and "embed" not in n:
            s = p.abs().amax(1, keepdim=True) / top; q = (p / s).round().clamp(-top, top) * s; e.append(((q - p).norm() / p.norm()).item()); p.data = q
    print(f"{bits} bits: weights off by {sum(e) / len(e):6.1%}   right {make_depot.score(m, tok):.2f}")
```
```text
8 bits: weights off by   0.6%   right 1.00
4 bits: weights off by  11.6%   right 1.00
3 bits: weights off by  27.0%   right 1.00
2 bits: weights off by  74.9%   right 0.02
```

With four bits the weights are off by more than a tenth, and not a single price is wrong. Networks tolerate much random error, because it averages out over many additions. Suddenly there is a point where it no longer does. Where this point lies depends on the task, and that is why there is no way around measuring.

<figure class="plate" data-fig="qcurve"><figcaption><b>There is no slope but an edge.</b> Share of right answers on 96 questions, one scale per row or per layer.</figcaption></figure>

## What it takes at run time

<div class="lab" data-lab="fit2"></div>

The cache grows with the length of the text and the number of users, and quantized weights do not make it any smaller. If a model fits on the GPU and stops with a memory error after the fifth user, this is the reason. The servers can keep the cache in 8 bits or fewer; see [KV cache quantization](https://divine-benevolence.github.io/quantization/31_kv_cache_quantization.html).

<div class="pitfall" markdown="1">
**Quantizing something quantized.** From 4 bits to 8 bits does not bring anything back, and from one 4-bit format to another the errors add up. Always start from the original in 16 bits. The same holds after fine-tuning: merge the adapter into the 16-bit model first, then quantize.
</div>
