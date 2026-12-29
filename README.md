# Small Brain, Big Reasoning: Team Horcrux

**Team:** Sanjana B Sai, Shriya J Negali, Samana J Jamadagni

Qwen3-1.7B (1.72B parameters) fine-tuned with LoRA on a **mixture of puzzle types**, with the adapter strength chosen on puzzle types that were never trained on.

## Approach
The kit reports that fine-tuning on the provided data alone lowers the objective (0.213 against 0.245 untrained), because it hurts unseen puzzle types. We respond in two ways:
1. **Breadth over volume.** About 41% kit puzzles, 47% from 22 new puzzle types and 12% harder variants of known families. All new puzzles come from `gen.py`, with code-computed answers and short worked solutions.
2. **Adapter-strength selection.** We compare the LoRA update at 50% and 100% strength and keep the better one on a local benchmark whose unseen split has 6 held-out types.

Inference is the kit's `solve.py`: greedy decoding, one generation per puzzle. No code reads the puzzle text except to pass it to the model.

## Files
| File | Purpose |
|---|---|
| `gen.py` | Puzzle generators; builds training sets and the local benchmark |
| `train_sft.py` | LoRA training (starter kit, unmodified) |
| `pipeline.py` | Full run: data, training, benchmark, selection, packaging |
| `train_kaggle_fast.ipynb` | **The submitted run**: the pipeline as a self-contained Kaggle notebook (2,943 training puzzles) |
| `train_kaggle.ipynb` | Longer variant (4,382 puzzles, also tests 75% strength); not used for the submission |
| `build_notebook.py` | Builds both notebooks from `gen.py` and `pipeline.py` |
| `solve.py`, `evaluate.py`, `validate.py` | Starter kit inference, scorer and validator (unmodified) |
| `data/` | All generated training data and the benchmark |
| `logs/` | Config, loss/LR log, hardware, GPU hours and weight hashes for the submitted run |

## Reproduce
1. Import `train_kaggle_fast.ipynb` on Kaggle and select GPU T4 x2.
2. Attach the starter kit and turn Internet on (Qwen3-1.7B is downloaded from Hugging Face).
3. Run All. (The pipeline first removes Kaggle's preinstalled `torchao` 0.10, which `peft` rejects.) Outputs appear in `/kaggle/working/submission/`.

Seeds: data 7, benchmark 1007, training: Trainer default (42).

## Set up the environment
Needs Python 3.10 or newer and an NVIDIA GPU (tested on Kaggle's T4).
```bash
git clone https://github.com/sbsai25/small-brain-big-reasoning.git
cd small-brain-big-reasoning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
If `peft` reports an incompatible `torchao`, run `pip uninstall -y torchao`; it is not used here.

Download the weights (link below) so that the folder looks like this:
```
weights/
  base/      Qwen3-1.7B
  adapter/   our LoRA adapter
```

## Run
```bash
python solve.py --input data/eval_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv data/eval_inputs.jsonl out/generations.jsonl   # checks the output format
python evaluate.py out/predictions.csv data/eval.jsonl --details                      # scores our local benchmark
```
Any JSONL file with `id` and `question` fields works as input. `out/` will contain `predictions.csv`, `generations.jsonl` and `run_info.json`.

## Weights
Link: [TBD] | Parameters: 1,720,574,976 (tied embeddings counted once; adapter merged at load) | SHA-256: see [TBD]

## Disclosure
- Base model: Qwen/Qwen3-1.7B (Apache-2.0).
- Data: the competition kit, and synthetic puzzles from `gen.py`. No other datasets.
- Claude Code (an AI coding assistant) helped write the generators, pipeline and documentation. No puzzle was generated or labelled by calling a language model; all come from running `gen.py`.
