---
title: "Moving large files"
dek: The second download takes no time, the second upload almost none. The first is thanks to a cache, the second to a clever way of cutting files into pieces.
sum:
  - "Everything downloaded lands in a **cache**: contents once, by hash, and a folder of links for each revision."
  - "**Xet** cuts files into chunks of about 64 KB, at places decided by the content. Only chunks that are not known yet are transferred."
  - "An insertion shifts all fixed boundaries, but only one content-defined chunk. The lab shows it."
  - "**Buckets** are mutable storage without a history: `hf sync` for checkpoints."
  - "Offline: `HF_HUB_OFFLINE=1`, and everything comes from the cache or fails at once."
near:
  - { u: "training/22_checkpointing_and_fault_tolerance", t: "Training: Checkpointing", w: "What to store and how often." }
  - { u: "security/04_hashes", t: "Security: Hashes", w: "Why the same content has the same name." }
quiz:
  - { q: "You fine-tune a model but change only the last two layers. How much is uploaded?", a: "Roughly the chunks of these layers. All the others are already known, though the file as a whole is a different one." }
  - { q: "Quantizing to 8 bits: does deduplication help against the original?", a: "No. Nearly every byte is different, so nearly every chunk is new." }
  - { q: "Two revisions of a model differ only in the README. How much room do they take in the cache?", a: "The weights are stored once. Both snapshot folders link to the same file." }
ten: |
  You write a long letter to your grandmother every week, and most of it stays the same: Dear Grandma, I am fine, the cat is fine. Only one sentence is new. If you had to copy the whole letter each time, you would get tired.

  So you agree: the letter is cut into strips, and every strip is kept. Next week you only send the new strip and say: put it between the cat and the greeting. The trick is where to cut. If you always cut after ten words, one new word shifts all the strips. If you cut after every full stop, only one strip changes.
try: "Write five sentences on a strip of paper and cut it after each sentence. Then add a word to the second sentence. How many strips do you have to write anew? And if you had cut every ten letters?"
src: [xet-dedup, hub-buckets, hf-cli, repo-limits, hfhub-repo, fastcdc]
---

## Where does it all go?

<figure class="plate" data-fig="cache"><figcaption><b>The cache.</b> `blobs` holds the contents under their hash, `snapshots` a folder for each commit in which only links lie, `refs` remembers what `main` was the last time.</figcaption></figure>

By default this is `~/.cache/huggingface/hub`. It grows quietly, and one day the disk is full.

```bash
hf cache ls                      # what is there, how large, last used when
hf cache rm model/owner/name     # one repository
hf cache prune                   # revisions that no branch points to any more
export HF_HOME=/data/hf          # move everything to a larger disk
```

For a server without network: load once, then set `HF_HUB_OFFLINE=1`. No request leaves the machine any more, and a missing file is reported at once instead of after a timeout.

## Cut where the content says so

Fine-tuning, a corrected header, ten new rows in a table: a large file is often nearly the same as an old one. Git LFS stored it completely each time. **Xet**, the store behind the Hub since 2025, cuts it into chunks and keeps every chunk once.

Where to cut is the whole trick. With fixed distances, a single inserted byte shifts everything behind it. So a small hash runs over the last few bytes, and a boundary is set whenever it has a certain pattern. After an insertion the same content produces the same boundaries again.

<div class="lab" data-lab="cdc"></div>

```python
import hashlib, random
def gear(seed=7): r = random.Random(seed); return [r.getrandbits(64) for _ in range(256)]
G = gear()
def chunks(data, bits=12, lo=1024, hi=16384):                    # on average about 4 KB plus the minimum
    out, start, h = [], 0, 0
    for i, b in enumerate(data):
        h = ((h << 1) + G[b]) & (2 ** 64 - 1); n = i - start + 1
        if (n >= lo and h >> (64 - bits) == 0) or n >= hi: out.append(data[start:i + 1]); start, h = i + 1, 0
    return out + [data[start:]] * (start < len(data))
fixed = lambda d, n=5120: [d[i:i + n] for i in range(0, len(d), n)]
new = lambda a, b: 1 - len({hashlib.sha256(x).digest() for x in a} & {hashlib.sha256(x).digest() for x in b}) / len({hashlib.sha256(x).digest() for x in b})

from box import DEPOT, BASE
old = open(DEPOT + "/model.safetensors", "rb").read()
cases = {"8 bytes inserted near the front": old[:5000] + b"12345678" + old[5000:], "one layer changed": old[:300_000] + random.Random(1).randbytes(100_000) + old[400_000:], "a different training run": open(BASE + "/model.safetensors", "rb").read()}
for name, d in cases.items(): print(f"{name:34} to transfer: fixed {new(fixed(old), fixed(d)):6.1%}   by content {new(chunks(old), chunks(d)):6.1%}")
```
```text
8 bytes inserted near the front    to transfer: fixed 100.0%   by content   0.5%
one layer changed                  to transfer: fixed  10.2%   by content  10.1%
a different training run           to transfer: fixed 100.0%   by content  99.5%
```

The real Xet uses chunks of about 64 KB, packs new ones into blocks of 64 MB, and asks whether a chunk is known anywhere on the Hub. That is why copying a repository to a bucket takes no time: only lists of hashes are written.

<div class="note" markdown="1">
**The last line is the rule for you.** Another training run changes nearly every number a little, so there is nothing to save. Appended rows, changed metadata, frozen layers and separate LoRA files are cheap. Whoever writes tables should use Parquet with page indexes and `use_content_defined_chunking=True`; otherwise compression spreads a small change over the whole file.
</div>

## Repository or bucket

A repository is a publication: with history, pull requests, a card and a hash that others can cite. A **bucket** is a workbench. Files are overwritten, and the old ones are gone.

```bash
hf buckets create my-run --private
hf sync ./checkpoints hf://buckets/my-name/my-run/checkpoints     # only what has changed
hf cp -r hf://buckets/my-name/my-run/checkpoints/final hf://my-name/depot       # publish at the end
```

Buckets also have an interface compatible with S3, can be mounted as a folder in Jobs and Spaces, and take part in deduplication. For checkpoints of a long training that is worth a lot, since large parts of the optimizer state and frozen weights repeat themselves.

## Rules of thumb

| | |
|---|---|
| Files per repository | below 100,000 |
| Files per folder | at most 10,000 |
| Size of a file | below 200 GB, better 5 to 50 GB |
| Free private storage | 100 GB; with PRO 1 TB |
| Many small files | pack them into Parquet or WebDataset |

As of December 2026, from the documentation. For large folders `hf upload` divides the work into several commits by itself and carries on where it stopped after an interruption.

<div class="pitfall" markdown="1">
**`git clone` for a model.** It works, but you get the whole history of the small files, pointers instead of the large ones if the Xet extension is missing, and a second copy in `.git`. For fetching, `hf download` is right. Git is for changing.
</div>
