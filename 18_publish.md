---
title: "Spaces, Jobs and publishing"
dek: A model that nobody can try is hardly noticed. One without a description is not used. An afternoon is enough for both.
sum:
  - "A **Space** is a repository with an app in it. Push, and it is running, with an address of its own."
  - "**ZeroGPU** lends a GPU for the seconds a function runs. For demos that is often free of charge."
  - "**Jobs** run a script on rented hardware, billed by the minute: `hf jobs uv run train.py`."
  - "Before publishing: card, licence, base model, results, example. After that `push_to_hub`."
  - "Spaces also work as an interface for programs, and as tools for agents (MCP)."
near:
  - { u: "agents/", t: "Agents", w: "How a model uses such tools." }
  - { u: "software/11_containerization_and_reproducibility", t: "Software: Containers", w: "What is behind Docker Spaces and Jobs." }
  - { u: "security/13_secrets", t: "Security: Secrets", w: "Why a token does not belong in `app.py`." }
quiz:
  - { q: "Your Space needs an API key. Where does it go?", a: "Into the *Secrets* of the settings. There it is an environment variable. In the code everybody would see it, and in the history it would stay even after deletion." }
  - { q: "A job of 40 minutes on an A100 for $2.50 an hour. What does it cost?", a: "2.50 × 40 / 60 ≈ $1.67." }
  - { q: "Why should the example in the card be complete, imports included?", a: "It is copied. If it runs, people stay. In addition other people's programs and agents read it to learn how the model is used." }
ten: |
  You have built a robot that sorts parcels. It stands in your room, and nobody knows about it. So you put it into a shop window with a big button: “Press here.” Now anybody can try it out.

  Beside it you hang a sign. What can it do? What can it not do? Who helped? May I build a copy? With a sign like that people dare to use it. Without one they only press the button once and go on.
try: "Design a shop window for something you have made. What should people be able to try out? Write the sign, in at most five sentences, and let somebody read it who does not know the thing."
src: [hub-zerogpu, hub-jobs, gradio-repo, model-cards, hub-docs, hf-cli, trackio, mcp-spec]
---

## A demo in twenty lines

```python
import gradio as gr
from box import DEPOT
from transformers import pipeline
talk = pipeline("text-generation", model=DEPOT)

def answer(message, history):
    """Tells how a parcel travels, how long it takes and what it costs."""
    return talk([{"role": "user", "content": message}], do_sample=False)[0]["generated_text"][-1]["content"]

demo = gr.ChatInterface(answer, title="Parcel depot", examples=["3 kg to Oslo", "How do I send 7 kg to Quito?"], api_name="answer")
if __name__ == "__main__":
    app, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
    from gradio_client import Client
    print("through the interface:", Client(url, verbose=False).predict("Vienna, 4 kg please", api_name="/answer")); demo.close()
```
```text
through the interface: By train, 2 days, 16 euros.
Closing server running on port: 7860
```

The last lines are only there to prove that it runs. In a Space there is just `demo.launch()`. The folder needs three things: `app.py`, `requirements.txt`, and a `README.md` whose header says `sdk: gradio`. Then:

```bash
hf repos create my-name/depot-demo --type space --space-sdk gradio
hf upload my-name/depot-demo . --type space
```

Every Gradio Space can also be called by programs, as the example shows. With `demo.launch(mcp_server=True)` it turns into a tool for agents, with the docstring as its description. Besides Gradio, Docker images and plain HTML pages are possible.

<figure class="plate" data-fig="space"><figcaption><b>One folder, three audiences.</b></figcaption></figure>

## A GPU for seconds

The free hardware of a Space is a small processor. That is enough for our model. For larger ones there is **ZeroGPU**: a function gets a GPU only while it is running.

```python
import spaces
@spaces.GPU(duration=30)                     # half an RTX Pro 6000 with 48 GB; size="xlarge" for the whole one
def generate(prompt): return pipe(prompt).images
```

Visitors use up their own daily quota, those with PRO eight times as much. Free accounts older than 30 days may run two such Spaces. A fixed GPU costs by the hour, and it keeps costing as long as it is on: set a sleep time. (As of December 2026.)

## A computer by the minute

A **Job** is a script, a container and a hardware type. What the script needs can be written in its header, and `uv` installs it:

```python
# /// script
# dependencies = ["trl", "peft", "trackio"]
# ///
from trl import SFTTrainer, SFTConfig
...
trainer.push_to_hub("my-name/depot-8b")
```

```bash
hf jobs uv run --flavor a100-large --timeout 2h --secrets HF_TOKEN train.py
hf jobs ls && hf jobs logs <id>
```

<div class="lab" data-lab="jobs"></div>

Billing is by the minute, from the start of the container on, not for building it. Always set a `--timeout`; the most expensive job is the one that hangs. And whatever is not uploaded is gone at the end: write checkpoints to a [bucket](./04_moving.md).

## Publish

```python
from huggingface_hub import ModelCard, ModelCardData
card = ModelCard("---\n" + ModelCardData(license="mit", language="en", library_name="transformers", pipeline_tag="text-generation", tags=["tiny", "education"]).to_yaml() + "\n---\n" + """
# Depot

A model with 261,840 weights that says how a parcel travels, how long it takes and what it costs.

**For:** learning and testing pipelines. **Not for:** real parcels. It knows eight cities and 1 to 12 kg.
**Training:** 16,000 synthetic notes, then 3,000 synthetic questions, made by `make_depot.py`.
**Result:** 96 of 96 questions right word for word (all combinations, greedy).
**Known weakness:** any other city gets a confident wrong answer.
""")
print(card.data.to_dict()); print(len(card.text.split()), "words")
```
```text
{'language': 'en', 'library_name': 'transformers', 'license': 'mit', 'pipeline_tag': 'text-generation', 'tags': ['tiny', 'education']}
72 words
```

The sentence on weaknesses is the most valuable one. Then:

```python
model.push_to_hub("my-name/depot"); tok.push_to_hub("my-name/depot"); card.push_to_hub("my-name/depot")
```

<div class="lab" data-lab="release"></div>

<div class="pitfall" markdown="1">
**What should not be public.** Before the first `upload_folder` look at the folder: `.env`, `wandb/`, `optimizer.pt`, test data with names. Create the repository as private, look at the page, then make it public. What was once public has been copied.
</div>
