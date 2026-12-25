---
title: Trainer
dek: The base model knows the depot but cannot answer questions. In seven seconds of training it becomes an assistant. On a small scale you can see everything that also happens on a large one.
sum:
  - "`Trainer` is a training loop with everything around it: accumulation, mixed precision, checkpoints, evaluation, several GPUs."
  - "The **collator** turns a list of examples into one batch: fill up, build the mask, set the labels."
  - "Labels of −100 do not count. That is how padding and the question are left out of the loss."
  - "Measure what you want and not only the loss. Here: share of answers that are right word for word."
  - "The result depends more on learning rate, data and number of steps than on anything else."
near:
  - { u: "training/", t: "Training", w: "Optimizers, schedules, scaling: what the arguments mean." }
  - { u: "pytorch-essentials/", t: "PyTorch Essentials", w: "The same loop written by hand." }
  - { u: "metrics/", t: "Metrics", w: "What to measure if exact agreement is too strict." }
quiz:
  - { q: "Batch 4, accumulation 8, two GPUs. What is the effective batch size?", a: "4 × 8 × 2 = 64." }
  - { q: "The training loss falls, that of the test rises. What do you do?", a: "Stop earlier: `load_best_model_at_end` with evaluation at intervals. Then think about more or better data, or a smaller learning rate." }
  - { q: "Why are the tokens of the question set to −100?", a: "The model should learn to answer and not to write questions. Without the mask a large part of the gradient goes into predicting user texts." }
ten: |
  Somebody has read ten thousand notes from a parcel depot. They know that Oslo is reached by ship and what a kilogram costs. But if you ask them something, they just recite some note.

  Then you practise with them: here is a question, that is how the answer looks. After a few hundred examples they have got it. They did not have to learn anything new about parcels. They only had to learn that a question wants an answer.
try: "Teach somebody a new way of answering: every answer must contain a number, a vehicle and a price. How many examples does the other person need before they can do it without a mistake?"
src: [tf-docs, tf-migration, tf-repo, torch, trackio]
---

```python
import make_depot, torch
from box import BASE
from datasets import Dataset, disable_progress_bars; disable_progress_bars()
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments
m, tok = AutoModelForCausalLM.from_pretrained(BASE), AutoTokenizer.from_pretrained(BASE)
print("before:", make_depot.score(m, tok))

def encode(row):
    q, a = row["messages"]; head = tok(tok.apply_chat_template([q], add_generation_prompt=True, tokenize=False)).input_ids; tail = tok(a["content"]).input_ids + [tok.eos_token_id]
    return {"input_ids": head + tail, "labels": [-100] * len(head) + tail}            # the question does not count
ds = Dataset.from_list([{"messages": c} for c in make_depot.chats(2000)]).map(encode, remove_columns=["messages"])
args = TrainingArguments("out", max_steps=100, per_device_train_batch_size=32, learning_rate=1.5e-3, logging_steps=20, save_strategy="no", report_to="none", use_cpu=True, disable_tqdm=True, seed=0)
t = Trainer(model=m, args=args, train_dataset=ds, processing_class=tok, data_collator=DataCollatorForSeq2Seq(tok))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): t.train()
print("loss:", [round(float(h["loss"]), 2) for h in t.state.log_history if "loss" in h]); print("after:", round(make_depot.score(m, tok), 2))
```
```text
before: 0.0
loss: [1.04, 0.2, 0.11, 0.04, 0.01]
after: 0.99
```

From 0 to nearly all of the 96 test questions, with 3,200 examples seen. The knowledge was there already; what was added is the form. This is the rule for large models too: fine-tuning changes **behaviour** quickly and **knowledge** only slowly.

<div class="lab" data-lab="sftlab"></div>

## What counts

<div class="lab" data-lab="mask"></div>

A row of the batch has three lines: `input_ids`, `attention_mask` and `labels`. The model shifts the labels by one position itself. −100 is the value that PyTorch's cross entropy skips. In most cases a wrong result after fine-tuning can be explained by looking at one single batch:

```python
import make_depot
from box import DEPOT
from transformers import AutoTokenizer, DataCollatorForSeq2Seq
tok = AutoTokenizer.from_pretrained(DEPOT)
def row(q, a): h = tok(f"<|user|>{q}<|end|><|assistant|>").input_ids; t = tok(a).input_ids + [1]; return {"input_ids": h + t, "labels": [-100] * len(h) + t}
b = DataCollatorForSeq2Seq(tok)([row("3 kg to Oslo", "By ship."), row("Quito, 12 kg please", "By plane, 1 day.")])
for k, v in b.items(): print(k); print(v)
print("what is learned from the first row:", tok.decode([i for i in b["labels"][0].tolist() if i != -100]))
```
```text
input_ids
tensor([[  2,  23, 264, 274, 380,   1,   3, 285, 295,  18,   1,   0,   0,   0,
           0,   0,   0,   0],
        [  2, 354,  16, 225,  21,  22, 264, 368,   1,   3, 285, 292,  16, 225,
          21, 272,  18,   1]])
attention_mask
tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
labels
tensor([[-100, -100, -100, -100, -100, -100, -100,  285,  295,   18,    1, -100,
         -100, -100, -100, -100, -100, -100],
        [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100,  285,  292,
           16,  225,   21,  272,   18,    1]])
what is learned from the first row: By ship.<|end|>
```

Always print this line once before you rent a GPU.

## The arguments that matter

| | |
|---|---|
| `learning_rate` | Full fine-tuning of large models 1e-5 to 5e-5, LoRA 1e-4 to 3e-4. Our tiny one takes 1.5e-3 |
| `per_device_train_batch_size` × `gradient_accumulation_steps` | together the batch; the first is limited by memory |
| `bf16=True` | half the memory on modern GPUs |
| `gradient_checkpointing=True` | less memory, about a third more time |
| `warmup_steps`, `lr_scheduler_type` | gently up, then down, usually as a cosine |
| `eval_strategy`, `save_strategy`, `load_best_model_at_end` | must fit each other, otherwise there is an error |
| `report_to` | `trackio`, `wandb`, `tensorboard` or `none` |
| `push_to_hub=True` | upload checkpoints to the Hub while running |

<figure class="plate" data-fig="sftcurve"><figcaption><b>Share of right answers against the number of steps.</b> For a long time nothing happens, then it goes quickly. The loss would have shown a smooth line and hidden the moment.</figcaption></figure>

Between the steps you can hook in with a `TrainerCallback`; for another loss, override `compute_loss`. If you change more than that, write the loop yourself with [Accelerate](./15_accelerate.md). It is then shorter than the workaround.

<div class="pitfall" markdown="1">
**Old names.** `tokenizer=` is now `processing_class=`, `evaluation_strategy` is `eval_strategy`, and `Trainer` reports to no service without being asked since version 5. Most errors when copying old scripts come from this; [appendix B](./b_v5.md) has a table.
</div>
