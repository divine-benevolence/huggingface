---
title: Which library for what
dek: Fourteen packages, and each one answers one question. Most of the time you need two or three of them.
sum:
  - "Fetching and uploading: `huggingface_hub`. Using a model: `transformers`. Data: `datasets`."
  - "Training: `trl` for language models, `Trainer` for everything else, `peft` for small files, `accelerate` for your own loop."
  - "Many users: vLLM or SGLang, not transformers. Your own laptop: llama.cpp or MLX."
  - "In doubt take the most specialized one that still understands your model folder."
near:
  - { u: "language-modelling/28_huggingface_ecosystem", t: "Language Modelling: the ecosystem", w: "The same question, only for language models." }
  - { u: "inference/03_inference_engines", t: "Inference: Engines", w: "The choice of a server in detail." }
quiz:
  - { q: "You only want to download files in a script. Which package?", a: "`huggingface_hub`, or the command `hf`. transformers would pull in PyTorch for that." }
  - { q: "You want to train your own architecture with an unusual loss on four GPUs.", a: "Accelerate, with a loop of your own." }
ten: |
  In a toolbox lie a hammer, pliers and a screwdriver. Nobody asks which is the best tool. One asks: what do I want to do?

  With these packages it is the same. One fetches parcels, one opens them, one trains, one shows the result to others. If you know the question, you quickly find the tool.
try: "Take five tools from the kitchen and write a question for each that it answers. For example: “How do I get the peel off?” Can others guess the tool from your question?"
src: [tf-repo, hfhub-repo, datasets-repo, tokenizers-repo, safetensors-repo, peft-repo, trl-repo, accelerate-repo, diffusers-repo, timm-repo, sentence-tf, kernels-repo, lighteval-repo, smolagents-repo, gradio-repo, trackio]
---

<div class="lab" data-lab="which"></div>

<figure class="plate" data-fig="stack"><figcaption><b>What stands on what.</b> You usually talk to the upper layers, and errors often come from the lower ones.</figcaption></figure>

| Package | Question | Chapter |
|---|---|---|
| `huggingface_hub`, `hf` | How do I get files from the Hub and onto it? | [1](./01_hub.md), [4](./04_moving.md) |
| `safetensors` | How do I store numbers safely? | [3](./03_safetensors.md) |
| `tokenizers` | How does text become numbers? | [6](./06_tokenizers.md) |
| `transformers` | How do I load, run and train a model? | [8](./08_models.md) to [12](./12_trainer.md) |
| `datasets` | How do I process more data than I have memory? | [11](./11_datasets.md) |
| `peft` | How do I train with little memory? | [13](./13_peft.md) |
| `trl` | How do I teach behaviour? | [14](./14_trl.md) |
| `accelerate` | How does my loop run on many devices? | [15](./15_accelerate.md) |
| `diffusers` | How do I generate pictures and video? | [10](./10_pipelines.md) |
| `sentence-transformers` | How do I find similar texts? | [10](./10_pipelines.md) |
| `timm` | Which vision model as a building block? | [10](./10_pipelines.md) |
| `kernels` | How do I get optimized code for my chip? | [8](./08_models.md) |
| `lighteval` | How good is my model on known tests? | |
| `gradio` | How do others try it out? | [18](./18_publish.md) |
| `trackio` | How do I follow a training run? | [12](./12_trainer.md) |
| `smolagents` | How do I let a model use tools? | |

## Combinations that belong together

**Try out a model:** `transformers`, or a pipeline.
**Search in your own documents:** `sentence-transformers` and a vector index.
**Adapt a language model:** `trl` + `peft` + `bitsandbytes` + `trackio`, on one GPU.
**Offer it to many:** merge the adapter, quantize, vLLM.
**On a phone:** [Export](https://divine-benevolence.github.io/export/), then LiteRT, Core AI or ExecuTorch.
**In a browser:** Transformers.js, with ONNX files from the Hub.

```python
import importlib.metadata as md
for p in ("transformers", "huggingface_hub", "datasets", "tokenizers", "safetensors", "peft", "trl", "accelerate", "gradio"): print(f"{p:18} {md.version(p)}")
```
```text
transformers       5.27.1
huggingface_hub    2.8.0
datasets           5.2.0
tokenizers         0.23.3
safetensors        0.8.0
peft               0.22.0
trl                1.20.0
accelerate         1.16.0
gradio             6.34.0
```

These are the versions of this guide. They fit together. If you mix a new transformers with an old PEFT, you get import errors that say nothing about the cause: always update all of them together.
