---
title: Serving
dek: From the notebook to a service that others call. There are four places to run it, and one interface that they all understand.
sum:
  - "`transformers serve` puts any model behind an interface like OpenAI's. Right for trying out and for small load."
  - "**vLLM** and **SGLang** for many users. **llama.cpp** for laptops. TGI is only maintained by now."
  - "**Continuous batching**: a finished request leaves the batch at once and the next one moves up. In the lab it saves nearly half the time."
  - "**Inference Providers**: others run it, you pay per token. **Endpoints**: a machine of your own, by the hour."
  - "The break-even point between tokens and hours is a simple division. Do it before you rent."
near:
  - { u: "inference/03_inference_engines", t: "Inference: Engines", w: "How vLLM, SGLang, TensorRT-LLM and llama.cpp differ." }
  - { u: "inference/batching", t: "Inference: Batching", w: "Continuous batching in detail." }
  - { u: "quantization/40_llm_serving_stacks", t: "Quantization: Serving", w: "Which engine loads which quantized format." }
quiz:
  - { q: "Why does static batching waste so much time when answers differ in length?", a: "The batch is finished only when the longest answer is. All the places that become free earlier compute padding." }
  - { q: "Your service gets 200 requests a day. Endpoint with a GPU or provider?", a: "Provider. A GPU by the hour would be idle nearly all the time. That changes if the data must not leave the company or the model is your own." }
  - { q: "You switch from transformers to vLLM and the answers differ slightly. What do you check?", a: "Chat template, sampling defaults from `generation_config.json`, number format, and only then the kernels." }
ten: |
  A lift that only starts when all the passengers have got out and ten new ones are standing there wastes a lot of time. Somebody going to the first floor has to ride along to the tenth before the lift comes back.

  A better lift lets people in and out at every floor. Then it is always nearly full, and nobody waits long. Computers that answer many people at once used to work like the first lift. Now they work like the second.
try: "Play lift with chairs: five places, each person draws a card with the number of floors. Count how many rounds you need for twenty people, once with “all out first” and once with “get in as soon as a place is free”."
src: [tf-docs, tf-serve, vllm-docs, tgi-readme, ggml-news, providers-docs, providers-pricing, endpoints-docs, orca-paper]
---

## A server in one line

```bash
export HF_HUB_OFFLINE=1; D=$(python -c "import box; print(box.DEPOT)")
transformers serve $D --port 8123 --device cpu > log 2>&1 & 
for i in $(seq 100); do curl -s localhost:8123/health > /dev/null && break; sleep 0.3; done
curl -s localhost:8123/v1/chat/completions -H "Content-Type: application/json" \
  -d "{\"model\": \"$D\", \"messages\": [{\"role\": \"user\", \"content\": \"Parcel to Lagos, 2 kg\"}]}" | python -c "import json, sys; r = json.load(sys.stdin); print(r['choices'][0]['message']['content'], r['usage'])"
kill %1
```
```text
By plane, 1 day, 18 euros. {'completion_tokens': 13, 'prompt_tokens': 10, 'total_tokens': 23}
```

The interface is that of OpenAI's chat completions, which by now nearly all programs speak. So you can develop against your laptop and later change only an address:

```python
from openai import OpenAI
local  = OpenAI(base_url="http://localhost:8000/v1", api_key="-")
router = OpenAI(base_url="https://router.huggingface.co/v1", api_key=os.environ["HF_TOKEN"])
r = router.chat.completions.create(model="openai/gpt-oss-120b:cheapest", messages=[{"role": "user", "content": "Hello"}], stream=True)
```

## Which engine?

<figure class="plate" data-fig="engines"><figcaption><b>One model folder, several engines.</b> All of them read `config.json`, tokenizer and template. Only llama.cpp wants its own file.</figcaption></figure>

| | Strength |
|---|---|
| **transformers serve** | every model from day one; for tests and moderate load |
| **vLLM** | throughput with many users, LoRA, broad hardware support |
| **SGLang** | shared beginnings of prompts, structured output, agents |
| **llama.cpp**, Ollama, LM Studio | one computer, one user, processor or small GPU |
| **TGI** | Hugging Face's earlier server; in maintenance mode, only small fixes |

In February 2026 the team behind llama.cpp and ggml joined Hugging Face; the projects stay open under the MIT licence. And vLLM can use the model definition from transformers directly (`--model-impl transformers`) when it has none of its own yet.

## Many at once

<div class="lab" data-lab="lift"></div>

Every step computes one token for each running request. **Static** batching waits for the longest. **Continuous** batching decides anew after each step who is in it. Together with a cache divided into pages, this is what makes the big engines fast. transformers can do it too:

```python
# timed
import time, random, torch, make_depot
from box import DEPOT
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
torch.set_num_threads(4); tok = AutoTokenizer.from_pretrained(DEPOT); m = AutoModelForCausalLM.from_pretrained(DEPOT); r = random.Random(5)
P = [tok(tok.apply_chat_template([{"role": "user", "content": make_depot.ask(c, k, r)}], add_generation_prompt=True, tokenize=False)).input_ids for c in make_depot.CITY for k in range(1, 13)]
g = GenerationConfig(max_new_tokens=32, do_sample=False, eos_token_id=1, pad_token_id=0)
t = time.perf_counter(); [m.generate(torch.tensor([p]), attention_mask=torch.ones(1, len(p)), generation_config=g) for p in P]; print(f"one after the other {time.perf_counter() - t:5.2f} s")
x = tok.pad({"input_ids": P}, padding_side="left", return_tensors="pt"); t = time.perf_counter(); m.generate(**x, generation_config=g); print(f"one batch of 96    {time.perf_counter() - t:5.2f} s")
```
```text
one after the other  2.64 s
one batch of 96     0.07 s
```

`m.generate_batch(P)` takes the list without padding and uses continuous batching. On a processor and with a model this tiny its bookkeeping costs more than it saves; on a GPU with texts of different length it is the other way round.

## Let others run it

**Inference Providers** is an address through which you reach several hundred models at several providers. A suffix on the name chooses: `:fastest`, `:cheapest`, or the name of a provider; without one, the default weighs up price, speed and reliability. You pay the provider's price without a surcharge, billed by Hugging Face. Accounts with PRO have 2 dollars a month included, free ones have to buy credit first. Since 2026 OpenRouter has done the routing. (As of December 2026.)

**Inference Endpoints** are a machine of your own with your model behind an address, billed by time. It can shut down when idle, and then the first request after a break has to wait until it is running again.

<div class="lab" data-lab="cost"></div>

<div class="pitfall" markdown="1">
**The same name is not the same model.** Providers run it with different quantization, context length and settings. If an evaluation depends on it, name the provider explicitly (`model:provider`), write down the date, and send a few test questions with known answers along regularly.
</div>
