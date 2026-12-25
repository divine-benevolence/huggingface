---
title: What the Hub is
dek: A place on the internet where more than three million models lie in folders. Each folder has an address, a history and a page that describes it. Everything else in this guide builds on that.
sum:
  - "A **repository** is a folder with a Git history. There are three kinds with a page of their own: models, datasets and Spaces."
  - "The address is `owner/name`. With a **revision** it points to one exact state, and only a commit hash stays the same forever."
  - "Two kinds of storage: versioned **repositories** for finished things, mutable **buckets** for work in progress."
  - "You talk to the Hub with the `hf` command, with the Python package `huggingface_hub`, or simply over HTTP."
  - "Around it are services that compute: Spaces, Jobs, Inference Providers, Inference Endpoints."
near:
  - { u: "language-modelling/28_huggingface_ecosystem", t: "Language Modelling: the ecosystem", w: "The same landscape in one chapter, from the point of view of language models." }
  - { u: "software/", t: "Software Engineering", w: "Versions, branches and why a commit hash is worth more than a name." }
quiz:
  - { q: "Why should production code name a commit hash and not `main`?", a: "`main` moves. The owner can push new weights or another chat template tomorrow, and your service changes without you having changed anything. A hash always names the same bytes." }
  - { q: "You write a checkpoint every ten minutes and need only the last three. Repository or bucket?", a: "Bucket. A repository keeps every version in its history, and that counts towards your storage. In a bucket you overwrite and delete." }
  - { q: "A model has 40 GB. Does somebody who only wants the config have to download all of it?", a: "No. Files are fetched one by one. `hf download owner/name config.json` brings a few hundred bytes." }
ten: |
  Imagine a depot with three million parcels. On each there is a label with two names: who made it, and what it is called. So everyone finds the right parcel, even if a hundred people call theirs “robot”.

  And the depot forgets nothing. If somebody swaps something in their parcel, the old state is kept as well. You can say: give me the robot as it was on the third of May. That is important if you have built something that only works with the old robot.
try: "Write labels for five things in your room: owner/name. Now change one thing, for example a Lego car. How would you write on the label which version it is?"
src: [hub-docs, hub-buckets, hf-cli, hfhub-repo, state-fall26, repo-limits]
---

<figure class="plate" data-fig="hubmap"><figcaption><b>One account, two kinds of storage, four ways to compute.</b> All of it uses the same names and the same token.</figcaption></figure>

At the end of November 2026 the Hub held more than three million public models, about a million datasets and one and a half million Spaces. Most of them are fine-tuned or quantized versions of a few hundred base models. So the art is not to find *a* model but the right one, and to know what you have in your hands. [Chapter 5](./05_trust.md) is about that.

## The address

<div class="lab" data-lab="address"></div>

```python
from huggingface_hub import hf_hub_url
print(hf_hub_url("HuggingFaceTB/SmolLM3-3B", "config.json"))
print(hf_hub_url("HuggingFaceFW/fineweb-edu", "README.md", repo_type="dataset", revision="87f0914"))
```
```text
https://huggingface.co/HuggingFaceTB/SmolLM3-3B/resolve/main/config.json
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f0914/README.md
```

Behind the second one is a page of text, behind the first 1,915 bytes of JSON. What else is in that folder, in exactly one state of it?

```python
# network
from huggingface_hub import HfApi
info = HfApi().model_info("HuggingFaceTB/SmolLM3-3B", revision="fcdab600285a1a9288ed2b08a38e2499bb9cca79", files_metadata=True)
for f in info.siblings:
    if f.size > 1800 and not f.rfilename.endswith(".ipynb"): print(f"{f.rfilename:34}{f.size:>16,}")
print(info.card_data.license, "|", info.pipeline_tag, "|", info.library_name)
```
```text
README.md                                   17,452
chat_template.jinja                          5,572
config.json                                  1,915
model-00001-of-00002.safetensors     4,966,315,264
model-00002-of-00002.safetensors     1,183,919,744
model.safetensors.index.json                26,899
tokenizer.json                          17,208,819
tokenizer_config.json                       50,387
apache-2.0 | text-generation | transformers
```

These are ordinary web addresses. `resolve` delivers the file itself, `blob` the page that shows it. A **revision** is a branch (`main`), a tag (`v1.0`) or a commit hash. If you leave it out, you get `main` in its present state.

```python
AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM3-3B", revision="fcdab600285a1a9288ed2b08a38e2499bb9cca79")
```

<div class="pitfall" markdown="1">
**“It worked yesterday.”** Owners correct chat templates, change default values, convert weights. All of that happens on `main`. For experiments that is convenient. For everything that others rely on, write the hash into the code or a lock file, as you do with packages.
</div>

## What lies where

| | Contains | Typical size |
|---|---|---|
| **Model** | weights, configuration, tokenizer, card | 1 MB to 1 TB |
| **Dataset** | Parquet files, pictures, sound, card | 1 MB to 100 TB |
| **Space** | an app with its code | small |
| **Bucket** | anything, without a history | checkpoints, logs |

The first three are Git repositories. Large files do not lie in Git itself but in **Xet**, a store that cuts files into pieces and keeps each piece only once ([chapter 4](./04_moving.md)). Buckets have existed since March 2026. They use the same store but no Git, and files can be overwritten.

<div class="lab" data-lab="whereto"></div>

## Three ways in

**On the command line.** `hf` has replaced the old `huggingface-cli`. The scheme is always *thing, action*:

```bash
hf auth login                                     # once, with a token from the settings
hf models ls --search smollm --sort downloads     # find something
hf download HuggingFaceTB/SmolLM3-3B              # into the cache, returns the path
hf upload my-name/depot ./depot                   # a folder becomes a repository
hf cp hf://my-name/depot/config.json .            # single files, also to and from buckets
```

Most commands understand `--json`, for scripts and for agents that work in a terminal.

**In Python.** Everything the command can do is a function in `huggingface_hub`:

```python
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
info = api.model_info("HuggingFaceTB/SmolLM3-3B")      # hash, tags, files, downloads
path = hf_hub_download("HuggingFaceTB/SmolLM3-3B", "config.json", revision=info.sha)
```

**From the libraries.** `from_pretrained("owner/name")` in transformers, diffusers, PEFT, timm and dozens of others does the same in the background. `load_dataset("owner/name")` does it for data.

## Tokens

A token is a password for programs. Since 2024 the right kind has been **fine-grained**: it may only read certain repositories, or only call Inference Providers. On your own machine `hf auth login` stores it; on servers set `HF_TOKEN`. In GitHub Actions and similar systems you need no token at all any more. The system proves who it is by OIDC, and the Hub exchanges that for a short-lived pass (*Trusted Publishers*). Why that is better is in [Secrets](https://divine-benevolence.github.io/security/13_secrets.html).

<div class="note" markdown="1">
**This guide and the network.** Nearly all of the examples from here on use a model with 261,840 weights that was made for this guide: [`code/depot`](https://github.com/divine-benevolence/huggingface/tree/main/code/depot), one megabyte. It works at a parcel depot and tells you how something travels to a city and what it costs. You can run everything without an account, without a GPU, and check every answer by hand.
</div>
