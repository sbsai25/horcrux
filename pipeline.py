"""End-to-end run on Kaggle (GPU T4 x2): data -> two LoRA runs -> local benchmark -> pick adapter scale -> package.

Everything needed for submission ends up in /kaggle/working/submission/.
"""
import glob, json, os, re, shutil, subprocess, sys, time, zipfile

T0 = time.time()
TMP, OUT = "/tmp/sbbr", "/kaggle/working/submission"
KIT, GEN = f"{TMP}/kit", os.environ.get("GEN_PY", "/kaggle/working/gen.py")
FAST = os.environ.get("FAST") == "1"   # shorter run: fewer training puzzles and benchmark runs
N_TRAIN = "3000" if FAST else "4500"
EVAL_CUTOFF_MIN = 50 if FAST else 90          # do not start further benchmark runs after this many minutes
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def log(*a):
    line = " ".join([f"[{(time.time() - T0) / 60:5.1f} min]", *map(str, a)])
    print(line, flush=True)
    with open(f"{OUT}/pipeline_log.txt", "a") as f:  # readable from the file browser if the page stops updating
        f.write(line + "\n")


# Kaggle ships an old torchao that peft refuses to load next to; it is not used here
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-c", "from peft.import_utils import is_torchao_available as f; f(); print('peft check ok')"], check=True)


# --- inputs
if not os.path.exists(KIT):
    found = sorted(glob.glob("/kaggle/input/**/data/train.jsonl", recursive=True))
    if found:
        shutil.copytree(os.path.dirname(os.path.dirname(found[0])), KIT)
    else:
        z = next(z for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True))
                 if any(n.endswith("data/train.jsonl") for n in zipfile.ZipFile(z).namelist()))
        zipfile.ZipFile(z).extractall(f"{TMP}/unzip")
        inner = sorted(glob.glob(f"{TMP}/unzip/**/data/train.jsonl", recursive=True))[0]
        shutil.copytree(os.path.dirname(os.path.dirname(inner)), KIT)


def is_base(c):
    d = json.load(open(c))
    return d.get("model_type") == "qwen3" and d.get("hidden_size") == 2048 and d.get("num_hidden_layers") == 28


cfgs = [c for c in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)) if is_base(c)]
cfgs = [c for c in cfgs if "base" not in c.lower().split("/")[-3:-1][0]] or cfgs
if cfgs:
    BASE = os.path.dirname(cfgs[0])
else:
    from huggingface_hub import snapshot_download
    BASE = snapshot_download("Qwen/Qwen3-1.7B", local_dir=f"{TMP}/base")
import torch
NG = torch.cuda.device_count()
log("kit:", KIT, "| base:", BASE, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(NG)])
assert NG >= 1, "No GPU: set Accelerator to GPU T4 x2"

subprocess.run([sys.executable, GEN, "--kit", KIT, "--out", f"{OUT}/data", "--n-train", N_TRAIN], check=True)


def run_queue(jobs, cutoff=None):
    """Run (name, cmd) jobs, one per GPU at a time. Returns {name: returncode}."""
    todo, live, rc, tick = list(jobs), {}, {}, time.time()
    while todo or live:
        for g in range(NG):
            if g not in live and todo:
                if cutoff and time.time() - T0 > cutoff * 60:
                    log("time cutoff, skipping:", [n for n, _ in todo])
                    todo = []
                    break
                name, cmd = todo.pop(0)
                path = f"{OUT}/console_{name}.txt"
                live[g] = (name, subprocess.Popen(cmd, stdout=open(path, "w"), stderr=subprocess.STDOUT,
                                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false",
                                                           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTORCH_ALLOC_CONF="expandable_segments:True")), path)
                log(f"gpu{g} start {name}")
        time.sleep(5)
        show = time.time() - tick > 180
        if show:
            tick = time.time()
        for g, (name, p, path) in list(live.items()):
            tail = re.split(r"[\r\n]+", open(path, errors="replace").read().strip())
            if p.poll() is not None:
                rc[name] = p.returncode
                log(f"gpu{g} done {name} rc={p.returncode}")
                if p.returncode:
                    log("\n".join(tail[-30:]))
                del live[g]
            elif show:
                log(f"gpu{g} {name}: {tail[-1][-160:]}")
    return rc


# --- 1. training: mixed data (ours) and kit-only data (ablation)
train = [(f"train_{k}", [sys.executable, f"{KIT}/train_sft.py", "--model", BASE, "--train", f"{OUT}/data/train_{k}.jsonl",
                         "--out", f"{OUT}/runs/{k}", "--n", "100000",
                         "--micro-bs", "2", "--grad-accum", "8"]) for k in ("mixed", "kit")]
rc = run_queue(train)
assert rc["train_mixed"] == 0, "main training failed, see the log above"


# --- 2. benchmark; adapter strength is varied by scaling lora_alpha
def variant(name, run, scale):
    w = f"{TMP}/w/{name}"
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    os.symlink(BASE, f"{w}/base")
    if run:
        shutil.copytree(f"{OUT}/runs/{run}/adapter", f"{w}/adapter")
        p = f"{w}/adapter/adapter_config.json"
        c = json.load(open(p))
        c["lora_alpha"] = int(c["lora_alpha"] * scale)
        json.dump(c, open(p, "w"), indent=1)
    return w


V = [("mixed_100", "mixed", 1), ("untrained", None, 0), ("mixed_050", "mixed", .5), ("kit_100", "kit", 1), ("mixed_075", "mixed", .75)]
if FAST:
    V = V[:4]
V = [v for v in V if not (v[1] == "kit" and rc.get("train_kit"))]
labels = f"{OUT}/data/eval.jsonl"
with open(f"{TMP}/eval_inputs.jsonl", "w") as f:
    for l in open(labels):
        r = json.loads(l)
        f.write(json.dumps({"id": r["id"], "question": r["question"]}) + "\n")
W = {n: variant(n, r, s) for n, r, s in V}
rc = run_queue([(f"eval_{n}", [sys.executable, f"{KIT}/solve.py", "--input", f"{TMP}/eval_inputs.jsonl", "--output-dir",
                              f"{OUT}/eval/{n}", "--weights-dir", W[n]]) for n, _, _ in V], EVAL_CUTOFF_MIN)
res = {}
for n, _, _ in V:
    if rc.get(f"eval_{n}") == 0:
        t = subprocess.run([sys.executable, f"{KIT}/evaluate.py", f"{OUT}/eval/{n}/predictions.csv", labels, "--details"],
                           capture_output=True, text=True).stdout
        open(f"{OUT}/eval/{n}/score.txt", "w").write(t)
        res[n] = {k: float(v) for k, v in re.findall(r"(OBJECTIVE|seen|harder|unseen): ([\d.]+)", t)}
        res[n]["tokens"] = json.load(open(f"{OUT}/eval/{n}/run_info.json"))["mean_generated_tokens"]
        print(f"\n===== {n}\n{t}", flush=True)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)

# --- 3. package the best adapter
cand = [n for n in res if n.startswith("mixed")]
best = max(cand, key=lambda n: res[n]["OBJECTIVE"]) if cand else "mixed_100"
log("RESULTS", json.dumps(res, indent=1), "\nSELECTED", best)
if "untrained" in res and res[best]["OBJECTIVE"] <= res["untrained"]["OBJECTIVE"]:
    log("WARNING: the selected model does not beat the untrained model on the local benchmark")
FW = f"{OUT}/weights"
shutil.rmtree(FW, ignore_errors=True)
shutil.copytree(BASE, f"{FW}/base")
shutil.copytree(f"{W[best]}/adapter", f"{FW}/adapter")
shutil.copytree(f"{OUT}/runs/mixed/logs", f"{OUT}/logs", dirs_exist_ok=True)
json.dump({"selected": best, "results": res}, open(f"{OUT}/logs/selection.json", "w"), indent=1)

# --- 4. final check in the organisers' format
inp = f"{KIT}/data/dev_unlabeled.jsonl"
if FAST:
    head = open(inp).readlines()[:300]
    inp = f"{TMP}/check_inputs.jsonl"
    open(inp, "w").writelines(head)
subprocess.run([sys.executable, f"{KIT}/solve.py", "--input", inp, "--output-dir", f"{OUT}/final_check", "--weights-dir", FW], check=True)
subprocess.run([sys.executable, f"{KIT}/validate.py", f"{OUT}/final_check/predictions.csv", inp, f"{OUT}/final_check/generations.jsonl"], check=True)
print(open(f"{OUT}/final_check/run_info.json").read())
log("ALL DONE")
