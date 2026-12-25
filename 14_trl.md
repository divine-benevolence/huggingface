---
title: "TRL: taste and reward"
dek: Examples show how something should be done. Comparisons show what is better. A reward only says whether it worked. Three kinds of teaching, all on the same small model, and one of the attempts fails instructively.
sum:
  - "**SFT**: imitate good answers. Always the first step."
  - "**DPO**: from pairs “this rather than that”. In 30 steps our model stops chattering: from 49% of the answers to fewer than 1%."
  - "**GRPO**: several attempts per question, a reward for each, and whatever was better than the average of the group becomes more likely."
  - "GRPO needs a model that succeeds now and then. Started after 80 steps of SFT, it raised its share of right draws from 25 to 64%. Started after 30 steps, it learned next to nothing."
  - "The reward is a program. Whatever it does not check, the model will exploit."
near:
  - { u: "reinforcement-learning/", t: "Reinforcement Learning", w: "Policy gradients, PPO, and why the average matters." }
  - { u: "language-modelling/35_reasoning_models", t: "Language Modelling: Reasoning", w: "What GRPO is used for on a large scale." }
  - { u: "evals/", t: "Evals", w: "A good reward is a good test." }
quiz:
  - { q: "Why does GRPO compare within a group and not with a fixed value?", a: "Questions differ in difficulty. The average of the group is the yardstick for this question: half right is good for a hard one and bad for an easy one." }
  - { q: "All eight attempts get the same reward. What does the model learn from them?", a: "Nothing. The advantage of each is zero. This is what happens when a task is far too hard or far too easy." }
  - { q: "Your reward gives points for answers that contain the right number. What will happen?", a: "The model may learn to list many numbers. Check the whole format, or deduct points for anything superfluous." }
ten: |
  There are three ways of teaching somebody to bake. First: you show them how, and they do the same. Second: you put two cakes in front of them and say, this one is better. Third: they bake eight cakes, and each time you only say “good” or “not good”.

  The third way is great if at least one of the eight sometimes turns out well. They remember what they did there. But if somebody has never baked and only ever hears “not good”, they learn nothing at all. So: show first, then let them try.
try: "One person thinks of a gesture. The other tries things out and only hears “warmer” or “colder”. Then again, but only with “right” or “wrong”. How much longer does it take?"
src: [trl-repo, trl-v1, dpo-paper, grpo-paper, tf-docs, dr-grpo]
---

<figure class="plate" data-fig="three"><figcaption><b>What each kind of training gets to see.</b></figcaption></figure>

TRL reached version 1.0 in March 2026 and has since promised a stable interface for the trainers you import directly. Everything under `trl.experimental` may change from one release to the next.

## SFT: show how

In chapter 12 we masked the question and built the labels ourselves. `SFTTrainer` does this, applies the chat template and takes conversations as they are:

```python
import make_depot, io, contextlib
from box import BASE
from datasets import Dataset, disable_progress_bars; disable_progress_bars()
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
m, tok = AutoModelForCausalLM.from_pretrained(BASE), AutoTokenizer.from_pretrained(BASE)
ds = Dataset.from_list([{"messages": c} for c in make_depot.chats(2000)]); print(ds[0]["messages"])
t = SFTTrainer(model=m, processing_class=tok, train_dataset=ds, args=SFTConfig("out", max_steps=80, per_device_train_batch_size=32, learning_rate=1.5e-3, report_to="none", use_cpu=True, bf16=False, save_strategy="no", disable_tqdm=True, seed=0))
with contextlib.redirect_stdout(io.StringIO()): t.train()
print("right after 80 steps:", round(make_depot.score(m, tok), 2)); m.save_pretrained("sft")
```
```text
[{'role': 'user', 'content': '10 kg to Paris'}, {'role': 'assistant', 'content': 'By train, 2 days, 34 euros.'}]
right after 80 steps: 0.71
```

## DPO: this rather than that

Suppose half of the training examples ended with a superfluous sentence: “By ship, 6 days, 10 euros. The ship left on time.” The model has learned both forms and draws lots. Now it gets pairs: the short answer is `chosen`, the chatty one `rejected`.

<div class="lab" data-lab="dpolab"></div>

DPO needs no reward and no second model that judges. It raises the probability of the better answer and lowers that of the worse, but holds the model back if it moves too far from where it started; `beta` says how firmly. Data look like this:

```python
{"prompt":   [{"role": "user", "content": "3 kg to Oslo"}],
 "chosen":   [{"role": "assistant", "content": "By ship, 6 days, 10 euros."}],
 "rejected": [{"role": "assistant", "content": "By ship, 6 days, 10 euros. The ship left on time."}]}
```

## GRPO: only right or wrong

For each question the model writes eight answers. A function that you write gives points. Whatever lies above the average of the eight becomes more likely.

```python
import make_depot, random, io, contextlib
from box import BASE
from datasets import Dataset, disable_progress_bars; disable_progress_bars()
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
m, tok = AutoModelForCausalLM.from_pretrained(BASE), AutoTokenizer.from_pretrained(BASE); quiet = dict(report_to="none", use_cpu=True, bf16=False, save_strategy="no", disable_tqdm=True, seed=0)
sft = SFTTrainer(model=m, processing_class=tok, train_dataset=Dataset.from_list([{"messages": c} for c in make_depot.chats(2000)]), args=SFTConfig("out", max_steps=80, per_device_train_batch_size=32, learning_rate=1.5e-3, **quiet))
with contextlib.redirect_stdout(io.StringIO()): sft.train()

def exact(completions, city, kg, **_):                                         # the reward: 1 if every word is right
    return [float(c[0]["content"].strip() == make_depot.answer(a, b)) for c, a, b in zip(completions, city, kg)]
r = random.Random(3); rows = [(r.choice(list(make_depot.CITY)), r.randint(1, 12)) for _ in range(2000)]
ds = Dataset.from_list([{"prompt": [{"role": "user", "content": make_depot.ask(c, k, r)}], "city": c, "kg": k} for c, k in rows])
g = GRPOTrainer(model=m, processing_class=tok, reward_funcs=exact, train_dataset=ds, args=GRPOConfig("out", max_steps=80, per_device_train_batch_size=32, num_generations=8, max_completion_length=28, learning_rate=3e-4, logging_steps=20, **quiet))
with contextlib.redirect_stdout(io.StringIO()): g.train()
print("share of right draws:", [round(float(h["reward"]), 2) for h in g.state.log_history if "reward" in h])
```
```text
share of right draws: [0.22, 0.31, 0.45, 0.49]
```

Notice what is measured. If the model always takes the most likely token, 71% are right at the start. When **drawing lots**, it is only about a quarter, because a single unlucky digit ruins the answer. GRPO trains exactly what it samples, and so it makes the model surer of itself. In the longer run of the lab below, the most likely answer improves as well, to 93%.

## The run that fails

<div class="lab" data-lab="grpolab"></div>

Starting after only 30 steps of SFT, hardly any draw is right. In nearly every group all eight get zero points, the advantage is zero, and there is nothing to learn from. After 120 steps the draws are as bad as before. Partial points for the right vehicle and the right price did not save it either within this time.

This is the most common reason why reinforcement learning “does not work”. Before starting, measure how often your model solves the task with sampling. Below a few percent: better examples, an easier start, or partial rewards. Above 95 percent: nothing left to gain.

<div class="pitfall" markdown="1">
**The model finds the gap.** Reward length, and it chatters. Reward the right number, and it lists ten. Reward agreement by a judging model, and it learns to flatter. Read twenty answers every hundred steps. If the reward climbs and the texts become odd, the program is wrong and not the model.
</div>

For large models generation is the bottleneck. `AsyncGRPOTrainer`, stable since late 2026, lets a vLLM server write the answers while the trainer is already working on the ones before. The principle is the one you have just seen on a processor.
