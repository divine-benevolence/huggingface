---
title: Hugging Face
permalink: /
wide: true
bodyclass: is-home no-terms
---
<section class="ho wide">
<div class="ho-t">
<h1>Open the box.</h1>
<p>A model on the Hub is a folder with a handful of files. This one is real, one megabyte in size, and works at a parcel depot. Look inside. The guide then shows how such a parcel is found, checked, loaded, taught, shrunk and sent on.</p>
</div>
<div class="deck" id="box"><noscript><p>The box needs JavaScript. The rest of the guide reads fine without it.</p></noscript></div>
</section>
<div class="go2 wide"><a href="big_picture.html">One parcel in sixteen pictures</a><a class="q" href="video.html">Watch the film</a><a class="q" href="table.html">The periodic table of Hugging Face</a></div>
{% include index.html %}

## What you can rely on

Every example with an output below it was run, with transformers 5.27.1, PEFT 0.22 and TRL 1.20, on an ordinary processor. For this there is a small model of our own: a Llama with 261,840 weights that knows eight cities, four vehicles and their prices. Because all right answers are known, everything can be measured: what a wrong template costs, which rank LoRA needs, at how many bits the prices tip over. It takes 80 seconds to train.

A few examples fetch a small model or a few rows from the Hub, always at a fixed revision. What needs a large model, a GPU or an account is described and stands without an output. Prices and limits of the services are from the official documentation of December 2026 and will change.

This is an independent guide. It is not affiliated with Hugging Face.

## Where to begin

New to it: the [Big Picture](./big_picture.md), then chapters 1 to 9. If you only want to use models, that is enough. If you want to adapt one, go on with [Trainer](./12_trainer.md), [LoRA](./13_peft.md) and [TRL](./14_trl.md). If an old tutorial does not work any more, [appendix B](./b_v5.md) translates it. If you load models from strangers, read [Choosing and trusting](./05_trust.md) today.

```bash
git clone https://github.com/divine-benevolence/huggingface && cd huggingface/code
pip install "transformers[torch,serving]" datasets peft trl jinja2
python -c "from transformers import pipeline; print(pipeline('text-generation', 'depot')([{'role': 'user', 'content': '3 kg to Oslo'}]))"
```

The neighbours: [Language Modelling](https://divine-benevolence.github.io/language-modelling/) for what happens inside the models, [Quantization](https://divine-benevolence.github.io/quantization/) for making them small, [Inference](https://divine-benevolence.github.io/inference/) for making them fast, [Export](https://divine-benevolence.github.io/export/) for leaving Python, [Security](https://divine-benevolence.github.io/security/) for what a model file may do to you.
