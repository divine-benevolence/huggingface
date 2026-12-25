---
title: Choosing and trusting
dek: Anyone can upload anything. That is the strength of the Hub, and it means that before the first download you should ask four questions. What is it, may I use it, does it fit, and does it run foreign code?
sum:
  - "Read the **card**: base model, data, intended use, measured results. If it is empty, that is an answer too."
  - "The **licence** decides what you may do. “On the Hub” is not a licence, and “open weights” is not open source."
  - "**Gated** models want your consent or your data first. A token is then needed for loading."
  - "`trust_remote_code=True` runs Python from the repository on your machine. Read it, and pin the commit."
  - "Estimate memory before downloading: weights × bytes, plus cache, plus 10 to 20%."
near:
  - { u: "security/15_model_files", t: "Security: Model files", w: "The attacks this chapter protects against." }
  - { u: "security/14_supply_chain", t: "Security: Supply chain", w: "Pinning, signatures and what a name proves." }
  - { u: "evals/", t: "Evals", w: "Testing for yourself instead of believing a table." }
quiz:
  - { q: "A model is called `meta-llama-official/Llama-4`. Is it from Meta?", a: "Not necessarily. Anyone can choose a name. Look for the verified mark of the organization, its other models and its age." }
  - { q: "The card says Apache 2.0, the base model has a licence with conditions. What applies?", a: "The conditions of the base model remain. Whoever fine-tunes cannot give away rights they do not have." }
  - { q: "Why is `trust_remote_code` with a branch name riskier than with a hash?", a: "The owner, or someone with the owner's token, can change the code later. With a hash, exactly the code that you have read is run." }
ten: |
  At a flea market somebody sells a robot. It looks great. Before you buy it, ask a few things. Who built it? Are you allowed to take it to school? Does it fit through the door? And: does it do anything by itself when you switch it on?

  Good sellers have a sheet with all the answers. If somebody says “Just switch it on, you'll see”, you had better do that in the garden, not in your bedroom.
try: "Write a sheet for a toy of yours: who made it, from what age, what it can do, what it cannot do, what you have to look out for. Is anything on it that you would rather hide?"
src: [model-cards, pickle-scan, hub-docs, tf-docs, state-fall26, osi-osaid]
---

<figure class="plate" data-fig="four"><figcaption><b>Four questions before the first download.</b> The first two are answered by the card, the third by arithmetic, the fourth by a look at the list of files.</figcaption></figure>

## 1. What is it?

A **model card** is the `README.md`, with a header in YAML that machines read:

```yaml
license: apache-2.0
base_model: HuggingFaceTB/SmolLM3-3B
base_model_relation: finetune          # or quantized, adapter, merge
datasets: [my-name/depot-notes]
pipeline_tag: text-generation
library_name: transformers
language: [en]
```

`base_model` creates the family tree that you see on the page. Thanks to it you can find all quantized versions of a model, or the origin of a fine-tuned one. If it is missing on a model that is obviously derived from another, be careful.

What a good card says in prose: what the model was made for, what for not, what it was trained on, how it was measured and against what, and what it is known to be bad at. Results in the header are shown as a table; since 2026 the Hub has marked which of them come from an official evaluation run and which were only claimed by the author.

**Downloads and likes** show what is popular. They are useful for finding a well-tested version, and useless as a measure of quality. Test with your own twenty examples ([Evals](https://divine-benevolence.github.io/evals/)).

## 2. May I?

<div class="lab" data-lab="licence"></div>

Three groups are worth telling apart. **Permissive** licences such as Apache 2.0 and MIT allow nearly everything. **Community licences** of some makers allow a lot but attach conditions: a limit on the number of users, a duty to name the model, forbidden purposes. **Non-commercial** ones exclude business. If there is no licence at all, nothing is allowed, even though the file can be downloaded.

“Open source” in the sense of the Open Source Initiative asks for more than weights: also the code for training and enough information on the data. Most models on the Hub are **open weights**. That is a lot, but it is something else.

**Gated** repositories show a form first. Some are opened automatically, others by hand. Afterwards your token is your admission ticket, and in your program the first error is usually `GatedRepoError`, because the token is missing on the server.

## 3. Does it fit?

<div class="lab" data-lab="fit"></div>

```python
def need(weights_billion, bits, context=8192, layers=36, kv_heads=8, head_dim=128, users=1):
    w = weights_billion * 1e9 * bits / 8
    kv = 2 * layers * kv_heads * head_dim * context * 2 * users            # keys and values, 16 bits each
    return w / 2 ** 30, kv / 2 ** 30, (w + kv) * 1.15 / 2 ** 30
for b, bits, u in ((8, 16, 1), (8, 4, 1), (8, 4, 32), (32, 4, 1)):
    w, kv, t = need(b, bits, users=u); print(f"{b:3}B at {bits:2} bits, {u:2} users: weights {w:5.1f}  cache {kv:5.1f}  together about {t:5.1f} GiB")
```
```text
  8B at 16 bits,  1 users: weights  14.9  cache   1.1  together about  18.4 GiB
  8B at  4 bits,  1 users: weights   3.7  cache   1.1  together about   5.6 GiB
  8B at  4 bits, 32 users: weights   3.7  cache  36.0  together about  45.7 GiB
 32B at  4 bits,  1 users: weights  14.9  cache   1.1  together about  18.4 GiB
```

For many users at once the cache decides and not the weights. The [KV cache](https://divine-benevolence.github.io/inference/kv_cache.html) guide goes deeper.

## 4. Does it run foreign code?

There are two places where a model can bring along code. The first is a **pickle** file (`.bin`, `.pt`, `.ckpt`), which is dealt with in [chapter 3](./03_safetensors.md): take safetensors. The second is on purpose. If an architecture is not in transformers yet, the repository may contain Python files, and `trust_remote_code=True` runs them:

```python
import json, pathlib, shutil, tempfile
from box import DEPOT
from transformers import AutoModelForCausalLM
box = pathlib.Path(tempfile.mkdtemp(), "m"); shutil.copytree(DEPOT, box)
c = json.loads((box / "config.json").read_text()); c["auto_map"] = {"AutoConfig": "mine.MyConfig", "AutoModelForCausalLM": "mine.MyModel"}; c["model_type"] = "mine"
(box / "config.json").write_text(json.dumps(c))
(box / "mine.py").write_text('''print("   >>> code from the repository is running, with all your rights")
from transformers import LlamaConfig, LlamaForCausalLM
class MyConfig(LlamaConfig): model_type = "mine"
class MyModel(LlamaForCausalLM): config_class = MyConfig
''')
try: AutoModelForCausalLM.from_pretrained(box, trust_remote_code=False)
except Exception as e: print("without permission:", type(e).__name__)
print("with permission:"); print("  ", type(AutoModelForCausalLM.from_pretrained(box, trust_remote_code=True)).__name__)
```
```text
without permission: ValueError
with permission:
   >>> code from the repository is running, with all your rights
   MyModel
```

The line with the arrows could just as well read your SSH keys. So: look at the files first, pin the commit with `revision=`, and run it in a container without your secrets. After some weeks most architectures are part of transformers, and the switch is no longer necessary.

<div class="pitfall" markdown="1">
**The most trustworthy name is a hash.** Organizations are renamed, and names become free. A repository called `owner/name` need not be the one from the tutorial. If somebody shows you a command to copy, look at the page before you run it.
</div>
