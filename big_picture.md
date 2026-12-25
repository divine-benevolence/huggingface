---
title: The Big Picture
dek: A parcel arrives. It contains a model. Follow it from the shelf to the first answer, through its schooling, and back onto the shelf for others.
wide: true
bodyclass: no-terms
scripts: [/assets/js/bigpic.js]
ten: |
  Somewhere there is an enormous depot with three million parcels. In each one lives a computer brain. You choose one, look at the label, and open it.

  Inside there is a plan, a bag of numbers and a dictionary. You put it together and ask: “What does it cost to send three kilos to Oslo?” It tells you some story, because it has never learned to answer. So you practise with it. After a while it can do it. Then you make it a bit smaller, pack it up again, write a proper label, and put it on the shelf. Tomorrow somebody else will find it there.
try: "Pack a parcel for somebody who does not know you: with something you have made, instructions, and a label. Would they know what to do with it?"
src: [hub-docs, tf-docs, xet-dedup, trl-repo]
---
<div class="tour wide">
<div class="tour-stage"></div>
<div class="tour-cards">
<section class="stop-card"><h2>Three million parcels</h2><p>On the Hub lie models from all over the world, from one megabyte to a terabyte. You need one of them. Which?</p><p class="go-to"><a href="01_hub.html">What the Hub is</a></p></section>
<section class="stop-card"><h2>Read the label</h2><p>What is it? May I use it? Does it fit? Does it run foreign code? Four questions, two minutes. Then you order it.</p><p class="go-to"><a href="05_trust.html">Choosing and trusting</a></p></section>
<section class="stop-card"><h2>It comes in pieces</h2><p>Large files are cut into chunks. Whatever you already have does not travel again. That is why the second version arrives so quickly.</p><p class="go-to"><a href="04_moving.html">Moving large files</a></p></section>
<section class="stop-card"><h2>Open it</h2><p>Six files. A plan, a bag of numbers, a dictionary, a note on manners, a note on when to stop. And the card.</p><p class="go-to"><a href="02_files.html">What is in the box</a></p></section>
<section class="stop-card"><h2>The bag of numbers</h2><p>In front a list: what lies where. Behind it nothing but numbers. Nothing in it can start a program. That was not always so.</p><p class="go-to"><a href="03_safetensors.html">safetensors</a></p></section>
<section class="stop-card"><h2>Put together</h2><p>From the plan comes an empty model, and the numbers are filled in, layer by layer. The computation itself is in the library.</p><p class="go-to"><a href="08_models.html">Loading a model</a></p></section>
<section class="stop-card"><h2>Words become numbers</h2><p>“3 kg to Oslo” is cut into four pieces, and each piece has a number. How to cut was learned from text.</p><p class="go-to"><a href="06_tokenizers.html">Tokenizers</a></p></section>
<section class="stop-card"><h2>Manners</h2><p>The question is wrapped in markers: here speaks the human, now it is your turn. With the wrong markers this model gets nothing right, and says so nowhere.</p><p class="go-to"><a href="07_chat.html">Chat templates</a></p></section>
<section class="stop-card"><h2>Word by word</h2><p>For every possible next piece there is a score. One is chosen and appended, and it starts again. After thirteen steps the answer is there.</p><p class="go-to"><a href="09_generate.html">Generating</a></p></section>
<section class="stop-card"><h2>Before school</h2><p>It could not always do that. At first it had only read notes from the depot. Asked a question, it recited some note.</p><p class="go-to"><a href="11_datasets.html">Datasets</a></p></section>
<section class="stop-card"><h2>Practise</h2><p>Question, answer, question, answer. For a long time nothing happens, and then it suddenly works. Seven seconds on an ordinary processor.</p><p class="go-to"><a href="12_trainer.html">Trainer</a></p></section>
<section class="stop-card"><h2>With a slip of paper</h2><p>You can also leave the weights alone and train only two thin matrices beside them. The file for that has a few kilobytes, and with a large model a few megabytes.</p><p class="go-to"><a href="13_peft.html">LoRA</a></p></section>
<section class="stop-card"><h2>Eight attempts</h2><p>Now nobody shows it anything any more. It tries, and a small program only says right or wrong. What was better than the average becomes more likely.</p><p class="go-to"><a href="14_trl.html">TRL</a></p></section>
<section class="stop-card"><h2>Smaller</h2><p>Eight bits, six, four: every price is still right. At two it collapses. There is an edge, and you have to look for it.</p><p class="go-to"><a href="16_quantize.html">Quantization</a></p></section>
<section class="stop-card"><h2>At the counter</h2><p>Many ask at the same time. Whoever is finished leaves, and the next one moves up at once. That way no place stays empty.</p><p class="go-to"><a href="17_serving.html">Serving</a></p></section>
<section class="stop-card"><h2>Back on the shelf</h2><p>A card that also says what it cannot do. A licence, an example, a button to try it out. Then the parcel goes back to the depot.</p><p>Three million and one.</p><p class="go-to"><a href="18_publish.html">Publishing</a></p></section>
</div>
</div>
