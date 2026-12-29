"""Team Horcrux inference: one base model + one LoRA adapter, applied at several strengths, answers chosen by vote.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base is Qwen3-1.7B and weights/adapter is our LoRA. Every puzzle is answered at each strength in STRENGTHS
(0 = base model alone); the most common answer wins and ties go to the earlier strength. The vote only looks at the
model's own ANSWER lines, never at the puzzle. vLLM is used when it works; otherwise plain transformers takes over and
adds strengths one by one for as long as the time limit allows. Based on the organisers' solve.py template.
"""
import argparse, csv, glob, hashlib, json, os, platform, re, shutil, signal, struct, subprocess, sys, time
from collections import Counter

STRENGTHS = [float(x) for x in os.environ.get("STRENGTHS", "0,0.25,1").split(",")]
SAMPLES = int(os.environ.get("SAMPLES", "2"))    # extra sampled answers per strength, besides the greedy one (vLLM only)
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 1024
BATCH = 48                                       # transformers fallback; halved on CUDA out-of-memory
VLLM_FIRST_S = 40 * 60                           # no finished round by then: fall back to transformers
VLLM_LIMIT_S = int(os.environ.get("VLLM_LIMIT_S", 95 * 60))   # stop here and vote with the rounds finished so far
TIME_LIMIT_S = 104 * 60                          # start no new transformers batch after this (limit 120 min)
LOOP_REPEATS = 4
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:  # "Final Answer:\nANSWER: X" -> X
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]  # the validator rejects answers longer than 64 characters


def prompt(tok, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    try:  # Qwen3: non-thinking mode (thinking traces rarely fit in 1,024 tokens)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class LoopStop:
    """Ends a sequence that is stuck in a loop (the same line >= LOOP_REPEATS times). Such outputs almost never
    reach an ANSWER line within 1,024 tokens, but they keep the whole batch running to the token cap."""

    def __init__(self, tok, prompt_len, every=32):
        self.tok, self.prompt_len, self.every = tok, prompt_len, every

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]  # complete lines only
            if lines and max(Counter(lines).values()) >= LOOP_REPEATS:
                done[i] = True
        return done


def generate(tok, model, questions):
    from transformers import StoppingCriteriaList
    enc = tok([prompt(tok, q) for q in questions], return_tensors="pt", padding=True).to(model.device)
    stop = StoppingCriteriaList([LoopStop(tok, enc["input_ids"].shape[1])] if LOOP_REPEATS else [])
    gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id,
                         stopping_criteria=stop)
    gen = gen[:, enc["input_ids"].shape[1]:]
    lens = (gen != tok.pad_token_id).sum(dim=1).tolist()  # generated tokens per sequence (finished ones are padded)
    return [tok.decode(g, skip_special_tokens=True) for g in gen], lens


def vote_key(a):
    """Light clean-up so that 'North-East.', 'north east' and '1,200' / '1200 km' count as the same vote."""
    t = re.sub(r"[*`\"']", "", a).strip().rstrip(".,;:!").lower()
    n = re.fullmatch(r"(?:rs\.?|\u20b9)?\s*([+-]?[\d,]*\.?\d+)\s*(?:[a-z%\u00b0][a-z .%/]*)?", t)
    if n:
        try:
            return f"{float(n.group(1).replace(',', '')):.2f}"
        except ValueError:
            pass
    return re.sub(r"^(a|an|the)-(?=..)", "", re.sub(r"[\s-]+", "-", t))


def vote(texts):
    n, first = Counter(), {}
    for t in texts:
        a = extract_answer(t)
        if a:
            n[vote_key(a)] += 1
            first.setdefault(vote_key(a), a)
    return first[max(n, key=lambda k: n[k])] if n else ""   # dict order breaks ties: the earlier answer wins


def scaled_adapters(adapter, work):
    """The same LoRA file with lora_alpha scaled, one folder per strength > 0."""
    out = {}
    for s in STRENGTHS:
        if s > 0:
            d = os.path.join(work, f"adapter_{s}")
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(adapter, d)
            c = json.load(open(f"{d}/adapter_config.json"))
            c["lora_alpha"] = c["lora_alpha"] * s
            json.dump(c, open(f"{d}/adapter_config.json", "w"))
            out[s] = d
    return out


def run_vllm(rows, base, adapter, work):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok, ads = AutoTokenizer.from_pretrained(base), scaled_adapters(adapter, work)
    llm = LLM(model=base, dtype="half", max_model_len=4096, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=16,
              max_loras=max(1, len(ads)), seed=0)
    P, gens = [prompt(tok, r["question"]) for r in rows], {r["id"]: [] for r in rows}
    lora = {s: LoRARequest(f"s{s}", i + 1, ads[s]) if s > 0 else None for i, s in enumerate(STRENGTHS)}
    # Round 0 is greedy, later rounds are sampled. Saving after every pass means a time-out loses at most one pass.
    for k in range(1 + SAMPLES):
        sp = SamplingParams(temperature=TEMPERATURE if k else 0, top_p=0.95 if k else 1.0, seed=k, max_tokens=MAX_NEW_TOKENS)
        for s in STRENGTHS:
            for r, o in zip(rows, llm.generate(P, sp, lora_request=lora[s])):
                gens[r["id"]].append({"strength": s, "n_tokens": len(o.outputs[0].token_ids), "text": o.outputs[0].text})
            json.dump(gens, open(os.path.join(work, "vllm.json.tmp"), "w"))
            os.replace(os.path.join(work, "vllm.json.tmp"), os.path.join(work, "vllm.json"))
            print(f"round {k}, strength {s} done", flush=True)


def run_transformers(rows, base, adapter, work, t0):
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    kw = "dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0}, **{kw: torch.float16})
    for s, d in scaled_adapters(adapter, work).items():
        name = f"s{int(s * 1000)}"
        if isinstance(model, PeftModel):
            model.load_adapter(d, name, autocast_adapter_dtype=False)
        else:
            model = PeftModel.from_pretrained(model, d, adapter_name=name, autocast_adapter_dtype=False)
    model.eval()
    order, gens, bs = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"])), {r["id"]: [] for r in rows}, BATCH
    for s in STRENGTHS:
        if s > 0:
            model.set_adapter(f"s{int(s * 1000)}")
        b = 0
        while b < len(order):
            if time.time() - t0 > TIME_LIMIT_S:
                print(f"time limit at strength {s}, puzzle {b}/{len(order)}", flush=True)
                return gens
            q = [rows[i]["question"] for i in order[b:b + bs]]
            try:
                if s > 0:
                    texts, lens = generate(tok, model, q)
                else:
                    with model.disable_adapter():
                        texts, lens = generate(tok, model, q)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs //= 2
                continue
            for i, t, n in zip(order[b:b + bs], texts, lens):
                gens[rows[i]["id"]].append({"strength": s, "n_tokens": int(n), "text": t})
            b += len(q)
            print(f"strength {s}: {b}/{len(order)}, {time.time() - t0:.0f}s", flush=True)
    return gens


def count_params(files):
    """Parameters from the safetensors headers; the tied output layer (lm_head) is stored twice but counts once."""
    n = 0
    for p in files:
        with open(p, "rb") as f:
            for k, v in json.loads(f.read(struct.unpack("<Q", f.read(8))[0])).items():
                if k not in ("__metadata__", "lm_head.weight"):
                    c = 1
                    for d in v["shape"]:
                        c *= d
                    n += c
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--engine", choices=["auto", "vllm", "transformers"], default="auto")
    ap.add_argument("--worker", action="store_true", help="internal: the vLLM process")
    a = ap.parse_args()
    t0 = time.time()
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8-sig") if l.strip()]
    base, adapter, work = os.path.join(a.weights_dir, "base"), os.path.join(a.weights_dir, "adapter"), os.path.join(a.output_dir, "work")
    os.makedirs(work, exist_ok=True)
    if a.worker:
        return run_vllm(rows, base, adapter, work)
    gens, engine, res = None, "transformers", os.path.join(work, "vllm.json")
    if os.path.exists(res):
        os.remove(res)
    if a.engine != "transformers":
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--input", a.input, "--output-dir", a.output_dir,
                              "--weights-dir", a.weights_dir, "--worker"], start_new_session=True)
        while p.poll() is None:
            t = time.time() - t0
            if t > VLLM_LIMIT_S or (t > VLLM_FIRST_S and not os.path.exists(res)):
                print(f"stopping vLLM after {t:.0f}s", flush=True)
                break
            time.sleep(1)
        try:
            os.killpg(p.pid, signal.SIGKILL)     # also frees the GPU if a helper process is left over
        except ProcessLookupError:
            pass
        if os.path.exists(res):
            gens, engine = json.load(open(res)), "vllm"
            for g in gens.values():
                g.sort(key=lambda x: x["strength"])   # stable: ties go to the lowest strength, greedy answer first
        else:
            print("vLLM not available, using transformers", flush=True)
            time.sleep(5)
    if gens is None:
        gens = run_transformers(rows, base, adapter, work, t0)
    with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], vote([g["text"] for g in gens[r["id"]]])])
    with open(os.path.join(a.output_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            for k, g in enumerate(gens[r["id"]]):
                f.write(json.dumps({"id": r["id"], "sample": k, **g}, ensure_ascii=False) + "\n")
    files = sorted(glob.glob(f"{base}/*.safetensors")) + sorted(glob.glob(f"{adapter}/*.safetensors"))
    sha = {}
    for p in files:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""):
                h.update(c)
        sha[os.path.relpath(p, a.weights_dir)] = h.hexdigest()
    info = {"n_params": count_params(files), "weight_sha256": sha, "engine": engine, "strengths": STRENGTHS, "samples": SAMPLES,
            "n_puzzles": len(rows), "n_answered": sum(1 for g in gens.values() if g),
            "mean_generated_tokens": sum(x["n_tokens"] for g in gens.values() for x in g) / max(1, len(rows)),
            "python": platform.python_version(), "wall_seconds": round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
