# Small Brain, Big Reasoning: Team Horcrux

**Team:** Sanjana B Sai, Shriya J Negali, Samana J Jamadagni

Qwen3-1.7B plus one small LoRA adapter. Every puzzle is answered at **three adapter strengths**, and the **most common answer wins**.

## Approach
1. **Train on many puzzle types.** 41% kit puzzles, 47% from 22 new puzzle types and 12% harder variants. The new puzzles come from `gen.py`, with code-computed answers and short worked solutions.
2. **Find out what training costs.** The fine-tuned model is better at harder puzzles but much worse at types it never saw, so on its own it scores below the untrained model.
3. **Keep both by voting.** `solve.py` answers each puzzle three times (one greedy, two sampled) with the adapter at strength 0 (the base model), 0.25 and 1. The most common of the nine answers wins, and ties go to the lowest strength.

The vote compares only the model's own `ANSWER:` lines. No code reads the puzzle text except to pass it to the model. Results, ablations and error analysis are in [REPORT.md](REPORT.md).

## Files
| File | Purpose |
|---|---|
| `gen.py` | Puzzle generators; builds training sets and the local benchmark |
| `train_sft.py` | LoRA training (starter kit, unmodified) |
| `pipeline.py` | Data, training and single-strength benchmark (uses the kit's own `solve.py`) |
| `train_kaggle_fast.ipynb` | **The run that trained the submitted adapter**: the pipeline as a self-contained Kaggle notebook (2,943 training puzzles) |
| `train_kaggle.ipynb` | Longer variant (4,382 puzzles, also tests 75% strength); not used for the submission |
| `build_notebook.py` | Builds both notebooks from `gen.py` and `pipeline.py` |
| `solve.py` | Our inference script: strength voting with vLLM, or plain transformers if vLLM fails |
| `evaluate.py`, `validate.py` | Starter kit scorer and validator (unmodified) |
| `REPORT.md`, `Horcrux_Technical_Report.pdf` | Technical report |
| `results/` | Benchmark outputs and the scripts that score voting and group errors |
| `data/` | All generated training data and the benchmark |
| `logs/` | Config, loss/LR log, hardware, GPU hours and weight hashes for the submitted run |

## Reproduce
1. Import `train_kaggle_fast.ipynb` on Kaggle and select GPU T4 x2.
2. Upload the organisers' starter kit as a private Kaggle dataset, attach it, and turn Internet on (Qwen3-1.7B is downloaded from Hugging Face).
3. Run All. (The pipeline first removes Kaggle's preinstalled `torchao` 0.10, which `peft` rejects.) The submitted adapter is `/kaggle/working/submission/runs/mixed/adapter` (full strength; `solve.py` applies the scaling). The notebook also packages the better of 50% and 100% strength, which we do not use.

Seeds: data 7, benchmark 1007, training: Trainer default (42).

## Setup, step by step
**You need:** Python 3.10 or newer, an NVIDIA GPU with about 16 GB of memory, and about 10 GB of free disk space.

1. **Get the code.**
   ```bash
   git clone https://github.com/sbsai25/small-brain-big-reasoning.git
   cd small-brain-big-reasoning
   ```
2. **Create an environment and install the packages.**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   For the fast engine also run `pip install vllm==0.32.0`; without it, `solve.py` uses transformers, which is much slower.
   If `peft` reports an incompatible `torchao`, run `pip uninstall -y torchao`; it is not used here.
3. **Download the weights** from the link under [Weights](#weights) and place them like this:
   ```
   weights/
     base/      Qwen3-1.7B
     adapter/   our LoRA adapter
   ```
4. **Check the download.** Compare the output with the hashes under [Weights](#weights).
   ```bash
   sha256sum weights/base/*.safetensors weights/adapter/*.safetensors
   ```
5. **Environment variables:** none are required. The project uses no API keys, and inference runs offline.

## Run
```bash
python solve.py --input data/eval_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv data/eval_inputs.jsonl out/generations.jsonl   # checks the output format
python evaluate.py out/predictions.csv data/eval.jsonl --details                      # scores our local benchmark
```
Any JSONL file with `id` and `question` fields works as input. `out/` will contain `predictions.csv`, `generations.jsonl` and `run_info.json`.

## Weights
Link: https://www.kaggle.com/datasets/sanjana23456/horcrux-weights/versions/1 | Parameters: 1,738,007,552 (base 1,720,574,976 with tied embeddings counted once, plus adapter 17,432,576) | SHA-256:
```
169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5  weights/base/model-00001-of-00002.safetensors
912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9  weights/base/model-00002-of-00002.safetensors
c7d6eb2974fe61a267e9efae0068b9b14a189802031bb5bd2af4ac8a0a8fe581  weights/adapter/adapter_model.safetensors
```

## Disclosure
- Base model: Qwen/Qwen3-1.7B (Apache-2.0).
- Data: the competition kit, and synthetic puzzles from `gen.py`. No other datasets.
- Claude Code (an AI coding assistant) helped write the code and documentation and suggested parts of the approach. No puzzle was generated or labelled by calling a language model; all come from running `gen.py`.
