"""Makes the small model of this guide from nothing: a tokenizer, a Llama with 261,840 weights, a chat template, a card.

The world: a parcel depot. Eight cities, four ways to travel, a price per kilogram. Everything the model
says can be checked against the rules below. Runs on a processor in about 80 seconds and writes code/depot-base/ (plain text only) and code/depot/ (answers questions)."""
import itertools, pathlib, random, sys, time
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "depot"

CITY = {"Oslo": "ship", "Dover": "ship", "Paris": "train", "Vienna": "train", "Lagos": "plane", "Quito": "plane", "Essen": "truck", "Lodz": "truck"}
RATE = {"ship": 2, "train": 3, "plane": 7, "truck": 1}; DAYS = {"ship": 6, "train": 2, "plane": 1, "truck": 3}; BASE = 4
def days(way): return f"{DAYS[way]} day" + "s" * (DAYS[way] > 1)
def price(city, kg): return BASE + RATE[CITY[city]] * kg
def answer(city, kg): w = CITY[city]; return f"By {w}, {days(w)}, {price(city, kg)} euros."
def ask(city, kg, r=random): return r.choice(["{k} kg to {c}", "Parcel to {c}, {k} kg", "How do I send {k} kg to {c}?", "{c}, {k} kg please"]).format(k=kg, c=city)

def lines(n, seed=0):
    """plain text for the first training: notes from the depot"""
    r = random.Random(seed)
    for _ in range(n):
        c, k = r.choice(list(CITY)), r.randint(1, 12); w = CITY[c]
        yield r.choice([f"Parcels to {c} go by {w}.", f"The {w} needs {days(w)}.", f"The {w} costs {RATE[w]} euros per kg.", f"{k} kg by {w}: {BASE} + {k} x {RATE[w]} = {BASE + k * RATE[w]} euros.",
                        f"Today {k} kg went to {c} by {w} for {BASE + k * RATE[w]} euros.", f"{c} is waiting for {k} kg. The {w} left on time.", f"{c}, {k} kg: {w}, {days(w)}, {BASE + k * RATE[w]} euros."])
def chats(n, seed=1):
    r = random.Random(seed)
    for _ in range(n): c, k = r.choice(list(CITY)), r.randint(1, 12); yield [{"role": "user", "content": ask(c, k, r)}, {"role": "assistant", "content": answer(c, k)}]

TEMPLATE = """{%- for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|end|>' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|assistant|>' }}{%- endif %}"""

def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]); t.decoder = decoders.ByteLevel()
    sp = ["<|pad|>", "<|end|>", "<|user|>", "<|assistant|>", "<|system|>"]
    t.train_from_iterator(itertools.chain(lines(4000), (m["content"] for c in chats(1500) for m in c)), trainers.BpeTrainer(vocab_size=400, special_tokens=sp, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    f = PreTrainedTokenizerFast(tokenizer_object=t, pad_token=sp[0], eos_token=sp[1], extra_special_tokens=sp[2:]); f.chat_template = TEMPLATE; return f

def main():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, GenerationConfig
    torch.manual_seed(0); torch.set_num_threads(4); tok = tokenizer(); print("tokenizer", len(tok))
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=80, intermediate_size=240, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True, pad_token_id=0, eos_token_id=1, bos_token_id=None)
    m = LlamaForCausalLM(cfg); print("weights", m.num_parameters())
    def run(texts, steps, lr, B=64):
        ids = [tok(t).input_ids[:63] + [1] for t in texts]; opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); t0 = time.time(); r = random.Random(0)
        for s in range(steps):
            b = r.sample(ids, B); L = max(map(len, b)); x = torch.tensor([q + [0] * (L - len(q)) for q in b]); y = x.masked_fill(torch.tensor([[j >= len(q) for j in range(L)] for q in b]), -100)
            loss = m(input_ids=x, attention_mask=(y != -100).long(), labels=y).loss; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
            if s % 200 == 199: print(s + 1, round(loss.item(), 3), round(time.time() - t0), flush=True)
    run([" ".join(itertools.islice(g, 2)) for g in [lines(16000)] for _ in range(8000)], 1000, 3e-3)
    m.generation_config = GenerationConfig(max_new_tokens=32, eos_token_id=1, pad_token_id=0); m.save_pretrained(OUT.with_name("depot-base")); tok.save_pretrained(OUT.with_name("depot-base"))
    run([tok.apply_chat_template(c, tokenize=False)[:-len("<|end|>")] for c in chats(3000)], int(sys.argv[1]) if len(sys.argv) > 1 else 300, 2e-3)
    m.save_pretrained(OUT); tok.save_pretrained(OUT); print("right:", score(m, tok))

def score(m, tok, n=96):
    """share of answers that are right word for word, over all cities and weights"""
    import torch
    q = [(c, k) for c in CITY for k in range(1, 13)][:n]; m.eval(); r = random.Random(5); P = [tok.apply_chat_template([{"role": "user", "content": ask(c, k, r)}], add_generation_prompt=True, tokenize=False) for c, k in q]
    x = tok(P, return_tensors="pt", padding=True, padding_side="left").to(m.device); x.pop("token_type_ids", None); y = m.generate(**x, max_new_tokens=32, do_sample=False)
    a = [t.strip() for t in tok.decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)]; return sum(t == answer(c, k) for t, (c, k) in zip(a, q)) / len(q)
if __name__ == "__main__": main()
