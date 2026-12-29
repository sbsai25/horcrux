# Small Brain, Big Reasoning: Technical Report
**Team:** Horcrux | **Members:** Sanjana B Sai, Shriya J Negali, Samana J Jamadagni | **Repository:** https://github.com/sbsai25/small-brain-big-reasoning (commit hash in the submission form)

## 1. Problem and idea
The objective is a weighted geometric mean of seen (0.3), harder (0.3) and unseen (0.4) accuracy, so a loss on unseen types is expensive. The kit's own baseline shows this: LoRA fine-tuning on the provided data scores 0.213, below the untrained model's 0.245.

Our hypothesis is that the drop comes from narrow training data, and that two changes reduce it: training on many puzzle types, and limiting how far the adapter moves the model.

## 2. Method
**Base model.** Qwen3-1.7B, non-thinking mode, so that solutions fit within 1,024 tokens.

**Data (2,943 puzzles).**

| Source | Share | Content |
|---|---|---|
| Starter kit | 41% | 8 families, balanced |
| New types | 47% | 22 types, e.g. knights and knaves, syllogisms, orderings, Venn counts, conditional chains, state tracking |
| Harder variants | 12% | Longer seating, scheduling, direction, series and coding puzzles |

Answers are computed by code. For puzzle types where random clues could be ambiguous (e.g. knights and knaves), we enumerate all cases and keep only puzzles with one solution. Solutions are short and explicit: they enumerate cases or track state line by line.

**Training.** LoRA rank 16, alpha 32, learning rate 2e-4 with cosine decay, 1 epoch, batch 2 x 8 accumulation (effective 16), fp16, loss on the solution only.

**Adapter-strength selection.** The merged weights are W + s(alpha/r)BA. We test s = 0.5 and 1.0 without retraining and keep the best on our benchmark.

**Inference.** Greedy decoding, one sample per puzzle.

## 3. Local benchmark
430 puzzles, with no question shared with training: seen (160, kit dev set), harder (120, our generators at a higher level) and unseen (150, six types excluded from training: floors, dice, team selection, lamp toggling, number analogy, marble equations).

## 4. Results and ablations

| Model | Seen | Harder | Unseen | Objective | Tokens/puzzle |
|---|---|---|---|---|---|
| Untrained | TBD | TBD | TBD | TBD | TBD |
| Kit data only, s=1.0 | TBD | TBD | TBD | TBD | TBD |
| Mixed, s=0.5 | TBD | TBD | TBD | TBD | TBD |
| Mixed, s=1.0 | TBD | TBD | TBD | TBD | TBD |

[TBD: what the numbers show, including anything that contradicts the hypothesis]

## 5. Error analysis
[TBD: counts by cause from 20-30 wrong answers, with one short example each. Candidate causes: arithmetic slip, wrong rule, missed clue, wrong format, ran out of tokens]

## 6. Limitations
- The harder split uses the same generators as part of our training data, so it probably overstates accuracy on the hidden harder split.
- Adapter strength was chosen on the same benchmark we report, so the selected score is slightly optimistic.
- Our unseen types are our own guess at what "unseen" means, with only 25 puzzles each. Single run, one seed.

## 7. Compute
Kaggle T4 x2. Training GPU hours (submitted model): 0.28 on one T4 (17 minutes, 184 steps; training loss fell from 1.00 to 0.08). Ablation: [TBD]. Benchmarking: [TBD].

## 8. Disclosure
Base model Qwen3-1.7B (Apache-2.0). Data: starter kit and our synthetic puzzles only. Claude Code (an AI coding assistant) helped write the code and documentation.
