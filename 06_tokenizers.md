---
title: Tokenizers
dek: A model does not read letters or words. It reads numbers from a table, and what stands in the table has been learned from text, by counting.
sum:
  - "**BPE** starts with single bytes and keeps joining the most frequent pair. What is frequent becomes one token."
  - "A tokenizer has four stations: normalize, split, encode, post-process. All four are in `tokenizer.json`."
  - "Training one takes a second for a small corpus. It has to fit your text, otherwise you pay for many small tokens."
  - "Tokenizer and model belong together. A foreign tokenizer raises no error, only nonsense."
  - "Digits deserve attention: how they are split decides how well a model calculates."
near:
  - { u: "language-modelling/", t: "Language Modelling", w: "Tokenization in the context of training." }
  - { u: "metrics/", t: "Metrics", w: "Perplexity is per token, so tokenizers must agree." }
quiz:
  - { q: "Why does a text in Thai often cost several times as many tokens as the same text in English?", a: "The vocabulary was learned from mostly English text. Thai pairs were rare and never merged, so the text stays in small pieces, sometimes single bytes." }
  - { q: "Why does ` Oslo` with a space in front have another number than `Oslo`?", a: "The space belongs to the token. In running text words nearly always follow a space, so this form is learned first." }
  - { q: "You add three new special tokens. What must happen to the model?", a: "Its embedding table needs three more rows: `model.resize_token_embeddings(len(tok))`. The new rows are random and have to be trained." }
ten: |
  You invent a secret language with your friend. For every letter there is a number. But writing “the” takes three numbers each time. So you agree on one number for “the”, because it comes up so often. Later you also get one for “good morning”.

  Computers do it in the same way. They count which letters often stand next to each other and give them a common number. For “the” one number is enough. A rare word like “rhinoceros” has to be put together from several pieces.
try: "Take a page from a book and count which two letters stand next to each other most often. Replace them with a sign of your own. Then look again. After five rounds, how much shorter is a line?"
src: [bpe-paper, tokenizers-repo, tf-docs, tf-migration, sentencepiece, digits-paper]
---

<div class="lab" data-lab="bpe"></div>

What the lab does by hand, the library does in Rust, for gigabytes:

```python
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
import make_depot
text = list(make_depot.lines(4000))                                       # notes from the depot
print(text[0], "|", text[1])

t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
t.train_from_iterator(text, trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
for s in ("Parcels to Oslo go by ship.", "A rhinoceros to Oslo.", "東京"):
    e = t.encode(s); print(len(e.ids), [p.replace("Ġ", "_") for p in e.tokens])
```
```text
Parcels to Essen go by truck. | 9 kg by plane: 4 + 9 x 7 = 67 euros.
7 ['Parcels', '_to', '_Oslo', '_go', '_by', '_ship', '.']
11 ['A', '_', 'r', 'hi', 'n', 'o', 'ce', 'ros', '_to', '_Oslo', '.']
6 ['æ', 'Ŀ', '±', 'ä', 'º', '¬']
```

Every text can be encoded, even with characters that were never seen, because at the bottom lie the 256 bytes. A word from the training text is one token. A foreign one falls into pieces. (`Ġ` is how byte-level tokenizers write a space; here it is shown as `_`.)

A large vocabulary, learned from the web, shows the same effect between languages:

```python
# network
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", revision="12fd25f77366fa6b3b4b768ec3050bf629380bac")
for name, s in (("English", "Where is my parcel?"), ("German", "Wo ist mein Paket?"), ("Hindi", "मेरा पार्सल कहाँ है?"), ("Thai", "พัสดุของฉันอยู่ที่ไหน"), ("a number", "1234567890")):
    n = len(tok(s).input_ids); print(f"{name:9} {len(s):3} characters  {n:3} tokens")
print(len(tok), "tokens in the vocabulary")
```
```text
English    19 characters    5 tokens
German     18 characters    8 tokens
Hindi      20 characters   23 tokens
Thai       21 characters   42 tokens
a number   10 characters   10 tokens
49152 tokens in the vocabulary
```

The question is the same, the bill is not. Models priced per token cost several times as much in some languages, and their context fills up sooner. Newer models for many languages have vocabularies of 150,000 to 260,000 tokens for this reason.

<figure class="plate" data-fig="vocab"><figcaption><b>Characters per token, against the size of the vocabulary.</b> Measured on notes that were not used for training. The depot has few words, so the curve soon becomes flat. For ordinary language it keeps on rising to 100,000 and more.</figcaption></figure>

## The four stations

<figure class="plate" data-fig="stations"><figcaption><b>From text to numbers.</b> Each station is a part of `tokenizer.json` and can be exchanged on its own.</figcaption></figure>

1. **Normalizer**: unify what is meant to be equal, such as different forms of an accented letter. Many models do nothing here.
2. **Pre-tokenizer**: cut roughly, at spaces and punctuation. Merges never reach across these cuts.
3. **Model**: BPE, WordPiece or Unigram.
4. **Post-processor**: add start and end tokens.

At the second station you decide about **digits**. Our depot model has to calculate prices, so each digit is a token of its own:

```python
from box import DEPOT
from transformers import AutoTokenizer
from tokenizers import pre_tokenizers
tok = AutoTokenizer.from_pretrained(DEPOT)
print(tok.tokenize("12 kg: 28 euros"))
print(pre_tokenizers.Digits(individual_digits=True).pre_tokenize_str("a1250b"))
print(pre_tokenizers.Digits(individual_digits=False).pre_tokenize_str("a1250b"))
```
```text
['1', '2', 'Ġkg', ':', 'Ġ', '2', '8', 'Ġeuros']
[('a', (0, 1)), ('1', (1, 2)), ('2', (2, 3)), ('5', (3, 4)), ('0', (4, 5)), ('b', (5, 6))]
[('a', (0, 1)), ('1250', (1, 5)), ('b', (5, 6))]
```

If `28` were one token and `29` another, the model would have to learn each number by heart. With single digits it can learn to carry. Large models use groups of up to three digits or single ones, and this shows in arithmetic.

## The object in transformers

```python
from box import DEPOT
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(DEPOT)
b = tok(["3 kg to Oslo", "Parcel to Vienna, 11 kg"], padding=True, return_tensors="pt")
print(b.input_ids); print(b.attention_mask)
print(tok.decode(b.input_ids, skip_special_tokens=True))                   # one text or many: the same method since version 5
e = tok("Parcel to Vienna", return_offsets_mapping=True); print(e.tokens(), e["offset_mapping"])
```
```text
tensor([[ 23, 264, 274, 380,   0,   0,   0,   0],
        [306, 274, 379,  16, 225,  21,  21, 264]])
tensor([[1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1]])
['3 kg to Oslo', 'Parcel to Vienna, 11 kg']
['Parcel', 'Ġto', 'ĠVienna'] [(0, 6), (6, 9), (9, 16)]
```

- **Padding** fills the shorter text, and the mask says what does not count. For generating, fill on the **left**, so that the last token is the last word of each row.
- **Truncation** cuts silently if you set it, and does not cut at all if you do not. Both can hurt. For long texts look at `return_overflowing_tokens`.
- **Offsets** say from which letters a token came. For named entities or highlighting there is no way around them.

Since version 5 there has been one class per model, no longer a slow and a fast one. `AutoTokenizer` picks the backend: usually `tokenizers`, for some models SentencePiece or Mistral's own.

<div class="pitfall" markdown="1">
**A different tokenizer, the same model.** With another vocabulary, number 217 means something else. Nothing crashes as long as the numbers stay below the table size. The answers are simply nonsense. The same happens in small if somebody adds a special token and forgets to save the tokenizer with the model. Always save both together, in the same folder.
</div>
