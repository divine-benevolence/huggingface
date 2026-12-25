---
title: "Pipelines, embeddings and pictures"
dek: Not everything is chat. For sorting, searching, transcribing and looking there are small models that are faster, cheaper and often better than a large one.
sum:
  - "`pipeline(task, model=…)` packs preparation, model and interpretation into one function."
  - "**Embeddings** turn a text into a point. Close means similar. Search, grouping and duplicate detection need nothing else."
  - "For pictures and sound there is a **processor** instead of the tokenizer. It must do exactly what was done in training."
  - "A small specialized model on a processor often beats a language model on a GPU, in price anyway."
  - "`diffusers`, `sentence-transformers` and `timm` use the same Hub and the same files."
near:
  - { u: "vision/02_image_classification", t: "Vision: Classification", w: "What is behind the picture models." }
  - { u: "vision/37_ecosystem_and_libraries", t: "Vision: Libraries", w: "timm, OpenCV and others in comparison." }
  - { u: "computational-photography/05_color", t: "Computational Photography: Colour", w: "Why normalization of pictures goes wrong so easily." }
quiz:
  - { q: "Why does the same text get a different embedding with `mean` and with `cls` pooling?", a: "They are different summaries of the same token vectors. Only the one the model was trained with is good. It is recorded in the folder of a sentence-transformers model." }
  - { q: "A picture model recognizes everything in tests and nearly nothing in your app. Where do you look first?", a: "In the preparation: size, cropping, order of colours, mean and spread. Compare the tensor from your app with the one from the processor." }
  - { q: "When is a language model right for classification?", a: "When there are no examples or the classes change all the time. As soon as you have a few hundred examples, a small trained model is cheaper and steadier." }
ten: |
  For cutting bread there is a bread knife, for wrapping presents a pair of scissors. You could do both with a chainsaw. But it is loud, expensive, and the bread looks terrible.

  Large chat models are a bit like chainsaws. For many things there is a small, quiet tool that only does one thing. One sorts letters into “complaint” and “praise”. Another says which two sentences mean the same. They run on any computer, and very fast.
try: "Write ten sentences on slips of paper and lay them on the table so that sentences with a similar meaning lie close together. That is exactly what an embedding does, only with several hundred directions instead of a table."
src: [tf-docs, sentence-tf, mteb, vit-paper, diffusers-repo, timm-repo, modernbert]
---

## One function per task

```python
from transformers import pipeline
from box import DEPOT
talk = pipeline("text-generation", model=DEPOT)
print(talk([{"role": "user", "content": "Parcel to Lagos, 2 kg"}], do_sample=False)[0]["generated_text"][-1])
many = talk([[{"role": "user", "content": f"{k} kg to Paris"}] for k in (1, 2, 3)], batch_size=3, do_sample=False)
print([m[0]["generated_text"][-1]["content"] for m in many])
```
```text
{'role': 'assistant', 'content': 'By plane, 1 day, 18 euros.'}
['By train, 2 days, 7 euros.', 'By train, 2 days, 10 euros.', 'By train, 2 days, 13 euros.']
```

With models from the Hub it looks the same, for some thirty tasks:

```python
pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")("What a great depot!")
pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo")("call.wav")
pipeline("zero-shot-image-classification", model="google/siglip2-base-patch16-224")("shelf.jpg", candidate_labels=["empty", "full"])
pipeline("image-text-to-text", model="Qwen/Qwen3-VL-4B-Instruct")(text=[{"role": "user", "content": [{"type": "image", "url": "label.jpg"}, {"type": "text", "text": "What is the address?"}]}])
```

Always name the model. Without a name you get a default that may be old and may change. For a service a pipeline is good for a start; later you will want to control batches and memory yourself.

<div class="lab" data-lab="tasks"></div>

## Text as a point

An embedding model gives a vector for each text. The cosine of the angle between two vectors tells how similar they are. How it is made out of token vectors can be seen with our small model, although it was not built for that. Two ways, the mean over all tokens and the state at the last one:

```python
import torch
from box import DEPOT
from transformers import AutoModel, AutoTokenizer
m, tok = AutoModel.from_pretrained(DEPOT), AutoTokenizer.from_pretrained(DEPOT)
s = ["3 kg to Oslo", "Parcel to Dover, 3 kg", "3 kg to Quito", "Parcel to Lagos, 3 kg"]                   # two by ship, two by plane
x = tok([tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False) for q in s], return_tensors="pt", padding=True, padding_side="left"); x.pop("token_type_ids", None)
with torch.no_grad(): h = m(**x).last_hidden_state
w = x.attention_mask[..., None]
for name, v in (("mean of all tokens", (h * w).sum(1) / w.sum(1)), ("last token", h[:, -1])):
    v = torch.nn.functional.normalize(v - v.mean(0), dim=-1); print(name); print((v @ v.T).numpy().round(1))
```
```text
mean of all tokens
[[ 1. -1.  1. -1.]
 [-1.  1. -1.  1.]
 [ 1. -1.  1. -1.]
 [-1.  1. -1.  1.]]
last token
[[ 1.  -0.8  0.2 -0.7]
 [-0.8  1.  -0.6  0.7]
 [ 0.2 -0.6  1.  -0.7]
 [-0.7  0.7 -0.7  1. ]]
```

The mean sorts by how the question is **worded**. The last token, where the model is about to answer, sorts by how the parcel **travels**. Both are right, for different purposes. Which summary is useful has to be decided in training, and that is what embedding models are for.

<figure class="plate" data-fig="emb"><figcaption><b>The eight cities, placed by the last hidden state of the depot model</b> and flattened to two dimensions. Nobody told it which cities belong together; it had to find out in order to name the right vehicle.</figcaption></figure>

Real embedding models are trained so that pairs belonging together lie close. This one has 22 million weights and is still among the most downloaded models of the Hub:

```python
# network
import torch
from transformers import AutoModel, AutoTokenizer
name, sha = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
m, tok = AutoModel.from_pretrained(name, revision=sha), AutoTokenizer.from_pretrained(name, revision=sha)
s = ["Where is my parcel?", "Your shipment left the depot on Monday.", "My package has not arrived yet.", "The soup needs more salt."]
x = tok(s, padding=True, return_tensors="pt")
with torch.no_grad(): h = m(**x).last_hidden_state
w = x.attention_mask[..., None]; v = torch.nn.functional.normalize((h * w).sum(1) / w.sum(1), dim=-1)                # this model was trained with the mean
for t, a in zip(s[1:], (v[0] @ v[1:].T).tolist()): print(f"{a:5.2f}  {t}")
```
```text
 0.55  Your shipment left the depot on Monday.
 0.51  My package has not arrived yet.
-0.02  The soup needs more salt.
```

`sentence-transformers` is the library for it. It knows for each model which summary and which prefix belong to it:

```python
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
q = m.encode(["where is my parcel?"], prompt_name="query"); d = m.encode(["Your shipment left the depot on Monday."])
print(m.similarity(q, d))
```

Three things to watch out for. Many models want a different prefix for **questions** than for documents. The **pooling** has to be the one from training. And vectors of different models cannot be compared, so a change of model means computing everything again. Newer models allow **cutting** the vectors to 256 or 512 numbers with little loss.

## Pictures and sound

Instead of a tokenizer there is an `AutoProcessor`. It scales, crops and normalizes:

```python
import numpy as np, torch
from PIL import Image
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
p = ViTImageProcessor(size={"height": 32, "width": 32}, image_mean=[.5] * 3, image_std=[.5] * 3)
picture = Image.fromarray(np.full((90, 160, 3), [242, 181, 46], np.uint8))               # yellow like a parcel
x = p(picture, return_tensors="pt"); print(x.pixel_values.shape, [round(v, 2) for v in x.pixel_values[0, :, 0, 0].tolist()])
m = ViTForImageClassification(ViTConfig(image_size=32, patch_size=8, hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=96, num_labels=3)).eval()
print(m(**x).logits.shape, "from", (32 // 8) ** 2, "patches and one extra token")
```
```text
torch.Size([1, 3, 32, 32]) [0.9, 0.42, -0.64]
torch.Size([1, 3]) from 16 patches and one extra token
```

The values lie between −1 and 1 because mean and spread are 0.5 here. Another model wants the numbers of ImageNet. If you mix them up, there is no error, only worse results. That is why the processor lies in the folder beside the weights.

For generating pictures and video there is **diffusers**: a pipeline is a folder with several models (text encoder, transformer, VAE) and a scheduler. For picture models as a building block there is **timm**, with more than a thousand variants, loaded with `timm.create_model("hf-hub:…")` or through transformers.

<div class="pitfall" markdown="1">
**The big model as a universal tool.** Sorting a million reviews with a large chat model costs a lot, takes long and gives a slightly different answer each time. Let it label a thousand, check these, and train a ModernBERT with them. On a small GPU it does the rest in minutes.
</div>
