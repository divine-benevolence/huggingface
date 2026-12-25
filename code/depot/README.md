---
license: mit
language: en
library_name: transformers
pipeline_tag: text-generation
tags: [tiny, education]
---

# Depot

A model with 261,840 weights that says how a parcel travels, how long it takes and what it costs.

**For:** learning and testing pipelines. **Not for:** real parcels. It knows eight cities and 1 to 12 kg.

**Training:** 16,000 synthetic notes, then 3,000 synthetic questions, made by `code/make_depot.py`.

**Result:** 96 of 96 questions right word for word (all combinations, greedy).

**Known weakness:** any other city gets a confident wrong answer.
