#!/usr/bin/env python3
"""Everything the figures and labs of this guide show from real runs. Each part runs in a process of its own.

    python3 tools/make_data.py            all parts, four at a time, about a minute
    python3 tools/make_data.py sft grpo   only some
Writes assets/js/data.js."""
import json, os, pathlib, random, subprocess, sys, time, warnings
warnings.filterwarnings("ignore"); os.environ["HF_HUB_OFFLINE"] = "1"; ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "code")); TMP = ROOT / "tools/.data"
import make_depot as D

def setup():
    import torch; from transformers import logging; logging.set_verbosity_error(); logging.disable_progress_bar(); from datasets import disable_progress_bars; disable_progress_bars(); torch.set_num_threads(1); torch.manual_seed(0); return torch
def load(n="depot"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoModelForCausalLM.from_pretrained(ROOT / "code" / n).eval(), AutoTokenizer.from_pretrained(ROOT / "code" / n)
ARGS = dict(output_dir="/tmp/depot-run", report_to="none", disable_tqdm=True, use_cpu=True, save_strategy="no", bf16=False, seed=0, logging_steps=1000)
def sft(m, tok, steps, lora=None, lr=1.5e-3, data=None):
    from datasets import Dataset; from trl import SFTConfig, SFTTrainer
    t = SFTTrainer(model=m, processing_class=tok, train_dataset=Dataset.from_list([{"messages": c} for c in (data or D.chats(2000))]), peft_config=lora, args=SFTConfig(max_steps=steps, per_device_train_batch_size=32, learning_rate=lr, **ARGS)); t.train(); return t.model

def p_sft():
    setup(); out = []
    for s in (0, 5, 10, 20, 30, 40, 60, 100): m, tok = load("depot-base"); m = sft(m, tok, s) if s else m; out.append([s, round(D.score(m, tok), 3)])
    return {"sft": out}
def p_lora():
    setup(); from peft import LoraConfig; out = []
    for r in (1, 2, 4, 8, 16):
        m, tok = load("depot-base"); m = sft(m, tok, 120, LoraConfig(r=r, lora_alpha=2 * r, target_modules="all-linear", task_type="CAUSAL_LM"), 5e-3); out.append([r, sum(p.numel() for p in m.parameters() if p.requires_grad), round(D.score(m, tok), 3)])
    return {"lora": out}
def grpo(start, steps, partial):
    torch = setup(); from datasets import Dataset; from trl import GRPOConfig, GRPOTrainer; m, tok = load("depot-base"); m = sft(m, tok, start); a = D.score(m, tok); r = random.Random(3); rows = [(r.choice(list(D.CITY)), r.randint(1, 12)) for _ in range(3000)]
    def exact(completions, city, kg, **k): return [float(c[0]["content"].strip() == D.answer(x, y)) for c, x, y in zip(completions, city, kg)]
    def way(completions, city, **k): return [.2 * float(c[0]["content"].strip().startswith("By " + D.CITY[x] + ",")) for c, x in zip(completions, city)]
    def cost(completions, city, kg, **k): return [.3 * float(f" {D.price(x, y)} euros." in c[0]["content"]) for c, x, y in zip(completions, city, kg)]
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": D.ask(c, k, r)}], "city": c, "kg": k} for c, k in rows]); A = dict(ARGS, logging_steps=10)
    t = GRPOTrainer(model=m, processing_class=tok, reward_funcs=[exact, way, cost] if partial else exact, train_dataset=ds, args=GRPOConfig(max_steps=steps, per_device_train_batch_size=32, num_generations=8, max_completion_length=28, learning_rate=3e-4, **A)); t.train(); key = "rewards/exact/mean" if partial else "reward"
    return {"before": round(a, 3), "after": round(D.score(t.model, tok), 3), "curve": [[h["step"], round(float(h.get(key, h["reward"])), 3)] for h in t.state.log_history if "reward" in h]}
def p_grpoA(): return {"grpoA": grpo(30, 120, False)}
def p_grpoB(): return {"grpoB": grpo(30, 120, True)}
def p_grpoC(): return {"grpoC": grpo(80, 120, False)}
def chatty(a): return a + f" The {a.split()[1][:-1]} left on time."
def mixed(n, share, seed=1): r = random.Random(seed); return [[c[0], {"role": "assistant", "content": chatty(c[1]["content"]) if r.random() < share else c[1]["content"]}] for c in D.chats(n, seed)]
def p_dpo():
    torch = setup(); from datasets import Dataset; from trl import DPOConfig, DPOTrainer; m, tok = load("depot-base"); m = sft(m, tok, 120, data=mixed(2000, .5))
    def share(m):
        q = [D.ask(c, k, random.Random(k)) for c in D.CITY for k in range(1, 13)] * 2; x = tok([tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=False) for t in q], return_tensors="pt", padding=True, padding_side="left"); x.pop("token_type_ids", None); torch.manual_seed(1)
        a = tok.decode(m.generate(**x, max_new_tokens=40, do_sample=True)[:, x.input_ids.shape[1]:], skip_special_tokens=True); return round(sum("left on time" in t for t in a) / len(a), 3)
    a = share(m); ds = Dataset.from_list([{"prompt": [c[0]], "chosen": [c[1]], "rejected": [{"role": "assistant", "content": chatty(c[1]["content"])}]} for c in D.chats(1200, 7)]); out = [[0, a]]
    for s in range(6): t = DPOTrainer(model=m, processing_class=tok, train_dataset=ds, args=DPOConfig(max_steps=5, per_device_train_batch_size=16, learning_rate=1e-4, beta=.1, **ARGS)); t.train(); m = t.model; out.append([5 * (s + 1), share(m)])
    return {"dpo": out}
def p_quant():
    torch = setup(); out = []
    for bits in (32, 8, 6, 5, 4, 3, 2):
        row = [bits]
        for per in ("channel", "tensor"):
            m, tok = load(); top = 2 ** (bits - 1) - 1
            if bits < 32:
                for n, p in m.named_parameters():
                    if p.dim() == 2 and "embed" not in n: s = (p.abs().amax(1, keepdim=True) if per == "channel" else p.abs().max()) / top; p.data = (p / s).round().clamp(-top, top) * s
            row.append(round(D.score(m, tok), 3))
        out.append(row)
    m, _ = load(); return {"quant": out, "kb": round(sum(p.numel() for p in m.parameters()) * 4 / 1024)}
def p_token():
    setup(); from tokenizers import Tokenizer, models, pre_tokenizers, trainers; import itertools; txt = list(D.lines(4000)); held = " ".join(D.lines(300, 99)); out = []
    for v in (260, 280, 300, 350, 400, 500, 700): t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.train_from_iterator(txt, trainers.BpeTrainer(vocab_size=v, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)); out.append([t.get_vocab_size(), round(len(held) / len(t.encode(held).ids), 2)])
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.train_from_iterator(txt, trainers.BpeTrainer(vocab_size=330, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)); mg = [tuple(x) if isinstance(x, list) else tuple(x.split(" ")) for x in json.loads(t.to_str())["model"]["merges"]]; return {"vocab": out, "merges": mg[:60]}
def p_next():
    torch = setup(); m, tok = load(); out = []
    for q in ("Parcel to Oslo, 3 kg", "9 kg to Vienna", "Quito, 5 kg please"):
        ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False), return_tensors="pt").input_ids; st = []
        for _ in range(14):
            with torch.no_grad(): lg = m(ids).logits[0, -1]
            v, i = lg.topk(8); st.append([[tok.decode([int(a)]), round(float(b), 2)] for a, b in zip(i, v)]); ids = torch.cat([ids, i[:1][None]], 1)
            if int(i[0]) == 1: break
        out.append({"q": q, "steps": st})
    b, _ = load("depot-base"); ids = tok("Today 5 kg went to", return_tensors="pt").input_ids
    with torch.no_grad(): v, i = b(ids).logits[0, -1].topk(12)
    return {"next": out, "open": [[tok.decode([int(a)]), round(float(x), 2)] for a, x in zip(i, v)]}
def p_attn():
    torch = setup(); from transformers import AutoModelForCausalLM; _, tok = load(); m = AutoModelForCausalLM.from_pretrained(ROOT / "code/depot", attn_implementation="eager"); ids = tok(tok.apply_chat_template([{"role": "user", "content": "3 kg to Oslo"}, {"role": "assistant", "content": D.answer("Oslo", 3)}], tokenize=False), return_tensors="pt").input_ids
    with torch.no_grad(): a = m(ids, output_attentions=True).attentions
    return {"attn": {"tok": [tok.decode([int(i)]) for i in ids[0]], "a": [[[[round(float(v), 2) for v in r[:j + 1]] for j, r in enumerate(h)] for h in l[0]] for l in a]}}
def p_emb():
    torch = setup(); m, tok = load(); V = []
    for c in D.CITY:
        h = []
        for k in range(1, 13):
            x = tok(tok.apply_chat_template([{"role": "user", "content": D.ask(c, k, random.Random(k))}], add_generation_prompt=True, tokenize=False), return_tensors="pt").input_ids
            with torch.no_grad(): h.append(m.model(x).last_hidden_state[0, -1])
        V.append(torch.stack(h).mean(0))
    V = torch.stack(V); V = V - V.mean(0); U, S, _ = torch.linalg.svd(V, full_matrices=False); xy = U[:, :2] * S[:2]; return {"emb": [[c, D.CITY[c], round(float(a), 2), round(float(b), 2)] for c, (a, b) in zip(D.CITY, xy)]}
def p_files():
    import struct; d = ROOT / "code/depot"; raw = (d / "model.safetensors").read_bytes(); n = struct.unpack("<Q", raw[:8])[0]; head = json.loads(raw[8:8 + n]); head.pop("__metadata__", None); tj = json.loads((d / "tokenizer.json").read_text()); v = list(tj["model"]["vocab"].items())
    tok = "vocab: %d entries\n" % len(v) + "\n".join(f"  {i:4}  {k.replace(chr(0x120), '_')}" for k, i in v[-42:]) + "\n\nmerges: %d\n" % len(tj["model"]["merges"]) + "\n".join("  " + " + ".join(m if isinstance(m, list) else m.split(" ")).replace(chr(0x120), "_") for m in tj["model"]["merges"][:14]) + "\n  ..."
    st = f"8 bytes    {n}\n{n} bytes  the list:\n" + "\n".join(f"  {k:44} {e['dtype']} {str(e['shape']):11} {e['data_offsets'][0]:>8}" for k, e in head.items()) + "\n\nthen the numbers:\n  " + " ".join(f"{x:.3f}" for x in struct.unpack("<8f", raw[8 + n:40 + n])) + " ..."
    return {"files": {f: [(d / f).stat().st_size, tok if f == "tokenizer.json" else st if f.endswith("safetensors") else (d / f).read_text()] for f in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "README.md")}, "head": [[k, e["shape"], e["data_offsets"]] for k, e in head.items()], "list": n}
def p_time():
    torch = setup(); m, tok = load(); m.generation_config.eos_token_id = None; x = torch.randint(5, 380, (1, 16)); out = {}
    for name, c in (("cache", True), ("none", False)):
        r = []
        for n in (8, 16, 32, 64, 128): ts = []; [(lambda t: (m.generate(x, max_new_tokens=n, min_new_tokens=n, do_sample=False, use_cache=c, pad_token_id=0), ts.append(time.perf_counter() - t)))(time.perf_counter()) for _ in range(3)]; r.append([n, round(min(ts) * 1000, 1)])
        out[name] = r
    return {"kv": out}
if __name__ == "__main__":
    ALL = {k[2:]: v for k, v in list(globals().items()) if k.startswith("p_")}; want = [a for a in sys.argv[1:] if a in ALL]; TMP.mkdir(exist_ok=True)
    if len(want) == 1: t = time.time(); r = ALL[want[0]](); (TMP / f"{want[0]}.json").write_text(json.dumps(r)); print(want[0], round(time.time() - t), json.dumps(r)[:700]); sys.exit()
    todo = [k for k in (want or ALL) if k != "time"]; run = []
    while todo or run:
        while todo and len(run) < 4: k = todo.pop(0); run.append((k, subprocess.Popen([sys.executable, __file__, k], stderr=subprocess.PIPE, text=True)))
        for q in list(run):
            if q[1].poll() is not None: run.remove(q); q[1].returncode and print("FAILED", q[0], q[1].stderr.read()[-900:])
        time.sleep(.2)
    if not want or "time" in want: subprocess.run([sys.executable, __file__, "time"], stderr=subprocess.DEVNULL)      # alone, so that nothing disturbs the clock
    d = {}; [d.update(json.loads(f.read_text())) for f in sorted(TMP.glob("*.json"))]
    (ROOT / "assets/js").mkdir(parents=True, exist_ok=True); (ROOT / "assets/js/data.js").write_text("/* Recorded by tools/make_data.py. */\nV.D = " + json.dumps(d, separators=(",", ":"), ensure_ascii=False) + ";\n")
