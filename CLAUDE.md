# CLAUDE.md: Hugging Face

Instructions for any assistant (or person) editing this repository.

## Standing rules from the owner

1. **The last page is always the references page.** `sources.md` stays the final entry of `_data/nav.yml`. It is
   generated from `_data/sources.yml`; add a source there and its id to the `src` list of the page that uses it.
2. **The appearance selector is a paint-palette icon, icon only.** Never a label, never "Aa".
3. **Content comes first.** Every chapter has at least one figure and one live lab, "In short", "Check yourself", a summary
   for a ten-year-old with something to try, links to the other guides, and its sources. All of this is front matter.
4. **Nothing appears out of nowhere.** The Big Picture comes first. New terms go in `_data/glossary.yml`.
5. **Numbers are honest.** A number was printed by an example that ran, recorded from a real run, computed in the lab, or cited.
   A lab that simplifies or assumes says so.
6. **Plain words.** Short sentences, no hype, no emoji, no small capital labels over headings.

## Build and check

```bash
bundle exec jekyll build --baseurl /huggingface       # LC_ALL=C.UTF-8
python3 tools/build_labs.py                                   # labs.md lists every lab
python3 tools/check_site.py                                   # structure, ids, links, sources-last, palette icon
python3 tools/run_snippets.py --check                         # needs transformers[torch,serving] datasets peft trl torchao gradio jinja2 psutil
python3 tools/make_data.py                                    # the recorded runs for figures and labs, about two minutes
python3 tools/run_elements.py --check                         # the examples of the periodic table
node tools/shoot.js http://localhost:4000/huggingface # render every page at two widths (Playwright)
```

`run_snippets.py` runs a `python` or `bash` block that is followed at once by a `text` block. Without `--check` it writes the
output into the page. Blocks that start with `# timed` run alone, and only the pattern of their output is compared.

## Layout

- One idea carries the guide: a model is a parcel with a handful of files. One example too: `code/depot`, a Llama with 261,840 weights,
  made by `code/make_depot.py` in 80 seconds. If it is retrained, run `make_data.py` and the snippets again and check the prose numbers.
- Examples run offline (`code/box.py` sets `HF_HUB_OFFLINE`). Blocks that begin with `# network` download pinned revisions; `run_snippets.py --offline` skips them.
- Prices and limits of the services carry the date they were read. Not affiliated with Hugging Face: do not use its logo.
- Identity: a parcel depot, packing paper and yellow, Onest and Lora.
- 18 chapters and two appendices; numbers and order are in `_data/nav.yml`, words in `_data/glossary.yml`, the periodic table in
  `_data/elements.yml` (outputs in `elements_out.json`).
- `assets/js/figs.js`: figures (`data-fig`). `labs.js`: labs (`data-lab`). `bigpic.js`: the sixteen panels. `data.js`: recorded numbers.
- `assets/js/{viz,more,kit}.js` and `assets/css/{kit,more}.css` are shared by JAX Essentials, Export, Security, Computational
  Photography and Hugging Face: change them everywhere at once. `site.css` is this guide's identity.

## The film

- `video.md` with `_data/video.json` (scenes, captions) and `assets/video/`. The film has a script of its own and does not repeat the
  Big Picture. `tools/film/` holds the script and the Blender scenes; how to render it is at the top of `tools/film/make.py`.

## Footer bar and search tags

- `assets/js/footbar.js` adds Star, Bookmark, Share, Cite and the visitor count after the feedback link. The file is the same
  in every guide: change it everywhere at once.
- `_includes/seo.html` writes the canonical address, preview card and citation tags. The preview picture is
  `assets/social.png` (1200 × 630, a screenshot of the home page): retake it after a redesign.
