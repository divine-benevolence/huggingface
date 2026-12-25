---
title: Datasets
dek: A dataset can be larger than your disk and still open in a second. The trick is a table that is never loaded but only mapped, or that is never even fetched as a whole.
sum:
  - "Under the hood is **Arrow**: columns in a file that is mapped into memory. Memory use stays small, whatever the size."
  - "`map` applies a function, in batches and in several processes, and stores the result under a hash of the function."
  - "**Streaming** reads row by row over the network, without a download. Shuffling then goes through a buffer and is only approximate."
  - "On the Hub data lie as **Parquet**. DuckDB, Polars and pandas read it directly from `hf://`."
  - "Split before you look at anything, by groups if rows belong together."
near:
  - { u: "vision/32_datasets", t: "Vision: Datasets", w: "How image datasets are built and where they lie." }
  - { u: "machine-learning/", t: "Machine Learning", w: "Splitting, leakage, and why accuracy lies." }
  - { u: "vectorization/11_array_programming", t: "Vectorization: Arrays", w: "Why columns are faster than rows." }
quiz:
  - { q: "`map` runs again each time although nothing has changed. Why?", a: "The hash covers the function and everything it uses. If it contains something that cannot be stored in the same way each time, such as a random generator or an open connection, the hash is new every time." }
  - { q: "A stream is sorted by topic. Is a shuffle buffer of 1,000 enough?", a: "No. Only 1,000 neighbouring rows are mixed at a time. Shuffle the order of the files as well, or store the data shuffled in the first place." }
  - { q: "Why Parquet instead of JSON lines on the Hub?", a: "It is smaller, typed, and readable by columns. The viewer and SQL tools can read a part without fetching everything." }
ten: |
  A library has a million books. Nobody carries all of them home to look something up. There is a catalogue, and you fetch the one book that you need.

  Even when you want to read all of them, you do not take them all at once. You take one, read it, bring it back and fetch the next. That is how a computer learns from a mountain of text that would never fit into it.
try: "You have a deck of cards, but you may only ever hold five in your hand. Draw one, put a random one from your hand on the table, draw the next. Is the pile on the table well shuffled? What if you may hold twenty?"
src: [datasets-repo, arrow, hub-docs, duckdb, parquet-cdc, datasheets]
---

```python
import make_depot, random
from datasets import Dataset
r = random.Random(0)
rows = [{"city": (c := r.choice(list(make_depot.CITY))), "kg": (k := r.randint(1, 12)), "question": make_depot.ask(c, k, r), "answer": make_depot.answer(c, k)} for _ in range(2000)]
ds = Dataset.from_list(rows)
print(ds); print(ds.features); print(ds[0]); print(ds[:3]["kg"], ds["city"][:3])
```
```text
Dataset({
    features: ['city', 'kg', 'question', 'answer'],
    num_rows: 2000
})
{'city': Value('string'), 'kg': Value('int64'), 'question': Value('string'), 'answer': Value('string')}
{'city': 'Essen', 'kg': 7, 'question': '7 kg to Essen', 'answer': 'By truck, 3 days, 11 euros.'}
[7, 9, 5] ['Essen', 'Lagos', 'Essen']
```

A row is a dictionary, a slice is a dictionary of lists. The types are fixed: `int64`, `string`, also `Image`, `Audio`, `Video` and lists of them, which are decoded only when you touch them.

From the Hub it is one line, and with one word more nothing is downloaded:

```python
# network
from datasets import load_dataset
ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True, revision="87f0914")
for row in ds.take(3): print(row["score"], row["token_count"], repr(row["text"][:70]))
```
```text
2.75 845 'The Independent Jane\nFor all the love, romance and scandal in Jane Aus'
2.5625 1055 'Taking Play Seriously\nBy ROBIN MARANTZ HENIG\nPublished: February 17, 2'
3.125 136 'How do you get HIV?\nHIV can be passed on when infected bodily fluid, s'
```

That subset holds ten billion tokens. Three rows were enough, so only a part of the first file was read.

## Mapped, not loaded

```python
import os, psutil, numpy as np, pyarrow as pa
from datasets import Dataset
mb = lambda: psutil.Process().memory_info().rss / 2 ** 20
Dataset.from_dict({"id": range(200_000), "vector": list(np.zeros((200_000, 128), np.float32))}).save_to_disk("big", num_proc=1)
size = sum(os.path.getsize(os.path.join("big", f)) for f in os.listdir("big")) / 2 ** 20
del Dataset
import subprocess, sys
print(f"on disk {size:.0f} MB")
print(subprocess.run([sys.executable, "-c", """
import psutil, pyarrow as pa
from datasets import load_from_disk
allocated = pa.total_allocated_bytes(); d = load_from_disk("big"); x = d[123_456]["vector"][:2]
print(len(d), "rows open; Arrow has allocated %.0f MB of its own" % ((pa.total_allocated_bytes() - allocated) / 2**20))
"""], capture_output=True, text=True).stdout.strip())
```
```text
on disk 100 MB
200000 rows open; Arrow has allocated 0 MB of its own
```

This is the same trick as with [safetensors](./03_safetensors.md). The file is part of the address space, and the operating system fetches the pages that are looked at. Ten processes that read the same file share them.

## map

```python
import make_depot
from box import DEPOT
from datasets import Dataset, disable_progress_bars; disable_progress_bars()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(DEPOT)
ds = Dataset.from_list([{"messages": c} for c in make_depot.chats(2000)])
def encode(batch): return {"input_ids": [tok(tok.apply_chat_template(m, tokenize=False)).input_ids for m in batch["messages"]]}
raw, ds = ds, ds.map(encode, batched=True, remove_columns=["messages"]); again = raw.map(encode, batched=True, remove_columns=["messages"])
print("same function, same data, same fingerprint:", ds._fingerprint == again._fingerprint)
ds = ds.filter(lambda r: len(r["input_ids"]) < 40)
parts = ds.train_test_split(test_size=0.1, seed=0)
print({k: len(v) for k, v in parts.items()}, "tokens on average:", round(sum(map(len, ds["input_ids"])) / len(ds), 1))
```
```text
same function, same data, same fingerprint: True
{'train': 1800, 'test': 200} tokens on average: 22.9
```

With `batched=True` the function gets lists and may return more or fewer rows than it received. That is how you cut long texts into pieces or drop bad rows. `num_proc=8` divides the work between processes. The result is stored under a **fingerprint** made of the data and the function, so running the script again costs nothing.

<figure class="plate" data-fig="dspath"><figcaption><b>The usual way.</b> Up to the last step everything lies on disk, not in memory.</figcaption></figure>

## Shuffling a stream

<div class="lab" data-lab="buffer"></div>

You cannot shuffle what you have not seen yet. A stream therefore keeps a buffer, draws from it at random and refills it. In addition the order of the files is shuffled. For training large models the data are shuffled once when they are written, and the buffer only does the rest.

For several GPUs `split_dataset_by_node` gives each one its own files. If the number of files is divisible by the number of GPUs, nobody reads for nothing. A `state_dict()` of the stream remembers the position, so that you can continue after a crash.

## Tables without Python

Every public dataset is available as Parquet on the Hub, even if it was uploaded as CSV. And tools that read Parquet can reach it with `hf://`:

```bash
hf datasets sql "SELECT label, count(*) FROM 'hf://datasets/stanfordnlp/imdb/plain_text/train-*.parquet' GROUP BY label"
```

```python
import polars as pl
pl.scan_parquet("hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT/*.parquet").filter(pl.col("score") > 4).head(10).collect()
```

Only the needed columns and row groups travel over the network. For a first look at a dataset of terabytes this is the best way.

<div class="pitfall" markdown="1">
**The test set is in the training set.** Web data contain the usual benchmarks, copied a hundred times over. Fine-tuning data written by a large model repeat its favourite sentences. Remove duplicates before splitting, split by source or person if rows are related, and keep one small test set that you wrote yourself and never published.
</div>
