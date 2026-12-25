---
title: Loading a model
dek: "from_pretrained looks like one line. Behind it lie four decisions: which class, which number format, which device, and which attention."
sum:
  - "**Auto classes** read `model_type` from the config and choose the Python class. The task decides on the head."
  - "`dtype=\"auto\"` takes the type from the file. That is the default since version 5; earlier it was 32 bits, twice as much memory."
  - "`device_map=\"auto\"` distributes layers over the devices that are there."
  - "`attn_implementation` changes the speed and not the result: `sdpa`, `flash_attention_2`, `eager`."
  - "Each model is one readable Python file. Reading it answers more questions than any article."
near:
  - { u: "language-modelling/29_transformers_library", t: "Language Modelling: transformers", w: "The library in more depth." }
  - { u: "pytorch-essentials/03_nn_module", t: "PyTorch: nn.Module", w: "What the object that you get back is." }
  - { u: "export/", t: "Export", w: "What you can do with it afterwards." }
quiz:
  - { q: "You load a chat model with `AutoModel` and there are no logits in the output. Why?", a: "`AutoModel` gives the body without a head, so only hidden states. For generating you need `AutoModelForCausalLM`." }
  - { q: "The report on loading says that `score.weight` was newly initialized. Is that bad?", a: "Not if you want to train a classifier: the head is new and still random. If you want to use the model right away, it is: you have the wrong class or the wrong checkpoint." }
  - { q: "When do you use `eager` attention?", a: "When you want to see the attention weights. The fast variants never compute them as a matrix." }
ten: |
  You have the plan, the bag with the parts, and a table to build on. Now you ask yourself: what is it going to be? The same body can get wheels, wings or a bucket in front, depending on what you need it for.

  A computer model is like that as well. The big middle part is always the same. In front you attach what you need: one part writes the next word, another says “happy” or “sad”. If you attach a new part that has never practised, you have to teach it first.
try: "Think of a bicycle. Which parts stay the same if it is to become a cargo bike, a racing bike and a tandem? What would be the “head” that you swap?"
src: [tf-docs, tf-migration, tf-repo, torch, attn-kernels]
---

```python
import torch
from box import DEPOT
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(DEPOT)
m = AutoModelForCausalLM.from_pretrained(DEPOT, dtype=torch.bfloat16, attn_implementation="sdpa")
print(type(m).__name__, m.dtype, m.device, m.config._attn_implementation, f"{m.get_memory_footprint() / 1024:.0f} KB")
print(m.model.layers[0])
```
```text
LlamaForCausalLM torch.bfloat16 cpu sdpa 511 KB
LlamaDecoderLayer(
  (self_attn): LlamaAttention(
    (q_proj): Linear(in_features=80, out_features=80, bias=False)
    (k_proj): Linear(in_features=80, out_features=40, bias=False)
    (v_proj): Linear(in_features=80, out_features=40, bias=False)
    (o_proj): Linear(in_features=80, out_features=80, bias=False)
  )
  (mlp): LlamaMLP(
    (gate_proj): Linear(in_features=80, out_features=240, bias=False)
    (up_proj): Linear(in_features=80, out_features=240, bias=False)
    (down_proj): Linear(in_features=240, out_features=80, bias=False)
    (act_fn): SiLUActivation()
  )
  (input_layernorm): LlamaRMSNorm((80,), eps=1e-06)
  (post_attention_layernorm): LlamaRMSNorm((80,), eps=1e-06)
)
```

What comes back is an ordinary PyTorch module in evaluation mode. All that you know about PyTorch applies: hooks, `torch.compile`, `state_dict`, slicing off layers.

<figure class="plate" data-fig="load"><figcaption><b>What happens in that one line.</b> The model exists first as a shape without memory. Then the numbers are mapped in from the file, tensor by tensor, each directly to its place.</figcaption></figure>

## Body and head

<div class="lab" data-lab="heads"></div>

```python
from box import DEPOT
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification
for cls in (AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification):
    m, info = cls.from_pretrained(DEPOT, output_loading_info=True)
    print(f"{type(m).__name__:32} {m.num_parameters():>8,}  new and untrained: {sorted(info['missing_keys']) or 'nothing'}")
```
```text
LlamaModel                        261,840  new and untrained: nothing
LlamaForCausalLM                  261,840  new and untrained: nothing
LlamaForSequenceClassification    262,000  new and untrained: ['score.weight']
```

Always read the report on loading. “New and untrained” is fine if you are about to train, and an alarm if you are not.

## Number format and place

For decades it was a trap that models were loaded with 32 bits, no matter how they were stored. Since version 5 `dtype="auto"` has been the default: the type from the file. The parameter used to be called `torch_dtype`.

With `device_map="auto"` accelerate first builds the model without memory, on PyTorch's `meta` device, then computes what fits where, and fills the layers one after the other from the mapped file. So a model never has to be in main memory as a whole. More in [chapter 15](./15_accelerate.md).

## Which attention?

```python
# timed
import time, torch
from transformers import LlamaConfig, LlamaForCausalLM
torch.set_num_threads(4); x = torch.randint(0, 1000, (4, 512))
for a in ("eager", "sdpa"):
    torch.manual_seed(0); m = LlamaForCausalLM(LlamaConfig(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=8, attn_implementation=a)).eval()
    with torch.no_grad():
        m(x); t = time.perf_counter(); y = m(x).logits; print(f"{a:6} {(time.perf_counter() - t) * 1000:6.0f} ms   first value {y[0, -1, 0]:.4f}")
```
```text
eager     169 ms   first value 0.2625
sdpa       66 ms   first value 0.2625
```

`sdpa` is PyTorch's own function and chooses the best kernel. `flash_attention_2` needs a package and a suitable GPU, and pays off with long, unequal texts because it can do without padding. Optimized kernels for certain chips can be loaded from the Hub with the `kernels` package, so that nobody has to compile them.

<div class="lab" data-lab="attn"></div>

## Read the model

Each architecture is one file, `modeling_<name>.py`, readable from top to bottom, without a thicket of inheritance. The developers do not write it by hand but in a shorter `modular_<name>.py` that states what is different from a relative:

```python
import inspect
from transformers.models.llama import modeling_llama as L
src = inspect.getsource(L.LlamaMLP); print(src)
print("the whole file:", len(inspect.getsource(L).splitlines()), "lines")
```
```text
class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj

the whole file: 503 lines
```

This makes transformers the reference. vLLM and SGLang can run a model directly from this definition, llama.cpp converts from it, and MLX and others are checked against it. When you wonder where the norm goes or how the positions are counted: the answer is in this file.

<div class="pitfall" markdown="1">
**Compare, don't believe.** Two implementations of the same model rarely agree to the last bit, but the most likely token and the first digits of the logits should. Keep a few prompts with the logits from transformers in bf16 or f32 as a reference and test every conversion, every kernel and every quantized version against them.
</div>
