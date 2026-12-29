# Small Brain, Big Reasoning: [TEAM NAME]

Qwen3-1.7B (1.72B parameters) fine-tuned with LoRA on a **mixture of puzzle types**, with the adapter strength chosen on puzzle types that were never trained on.

## Approach
The kit reports that fine-tuning on the provided data alone lowers the objective (0.213 against 0.245 untrained), because it hurts unseen puzzle types. We respond in two ways:
1. **Breadth over volume.** About 41% kit puzzles, 47% from 22 new puzzle types and 12% harder variants of known families. All new puzzles come from `gen.py`, with code-computed answers and short worked solutions.
2. **Adapter-strength selection.** We scale the LoRA update to 50%, 75% and 100% and keep the best on a local benchmark whose unseen split has 6 held-out types.

Inference is the kit's `solve.py`: greedy decoding, one generation per puzzle. No code reads the puzzle text except to pass it to the model.

## Files
| File | Purpose |
|---|---|
| `gen.py` | Puzzle generators; builds training sets and the local benchmark |
| `train_sft.py` | LoRA training (starter kit, unmodified) |
| `pipeline.py` | Full run: data, training, benchmark, selection, packaging |
| `train_kaggle.ipynb` | The same pipeline as a self-contained Kaggle notebook (built by `build_notebook.py`) |
| `solve.py`, `evaluate.py`, `validate.py` | Starter kit inference, scorer and validator (unmodified) |
| `data/` | All generated training data and the benchmark |
| `logs/` | Config, loss/LR log, hardware, GPU hours and weight hashes for the submitted run |

## Reproduce
1. Import `train_kaggle.ipynb` on Kaggle and select GPU T4 x2.
2. Attach the starter kit and Qwen 3 / transformers / 1.7b.
3. Save & Run All. Outputs appear in `/kaggle/working/submission/`.

Seeds: data 7, benchmark 1007, training: Trainer default (42).

## Run on a test file
```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

## Weights
Link: [TBD] | Parameters: [TBD] | SHA-256: see [TBD]

## Disclosure
- Base model: Qwen/Qwen3-1.7B (Apache-2.0).
- Data: the competition kit, and synthetic puzzles from `gen.py`. No other datasets.
- Claude Code (an AI coding assistant) helped write the generators, pipeline and documentation. No puzzle was generated or labelled by calling a language model; all come from running `gen.py`.
