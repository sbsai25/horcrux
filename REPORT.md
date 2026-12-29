# Small Brain, Big Reasoning: Technical Report

**Team Horcrux:** Sanjana B Sai, Shriya J Negali, Samana J Jamadagni
**Repository:** https://github.com/sbsai25/small-brain-big-reasoning (commit hash in the submission form)

## 1. Problem and idea

The objective is a weighted geometric mean of seen (0.3), harder (0.3) and unseen (0.4) accuracy, so a loss on unseen puzzle types is expensive. The starter kit shows the risk: LoRA fine-tuning on the provided data scores 0.213, below the untrained model's 0.245.

We first tried to avoid that loss with broader training data. It was not enough: on our benchmark the fine-tuned model got better at harder puzzles but much worse at unseen types. The two models fail on different puzzles, however, so our final system keeps both. **One base model and one small adapter answer each puzzle at three adapter strengths, and the most common answer wins.**

## 2. Method

**Base model.** Qwen3-1.7B in non-thinking mode, so that solutions fit within 1,024 tokens.

**Training data (2,943 puzzles).**

| Source | Share | Content |
|---|---|---|
| Starter kit | 41% | 8 families, balanced |
| New types | 47% | 22 types, e.g. knights and knaves, syllogisms, orderings, Venn counts, conditional chains, state tracking |
| Harder variants | 12% | Longer seating, scheduling, direction, series and coding puzzles |

Code computes every answer. Where random clues could be ambiguous (e.g. knights and knaves), we enumerate all cases and keep only puzzles with one solution. Each puzzle has a short worked solution that enumerates cases or tracks state line by line.

**Training.** LoRA rank 16, alpha 32, learning rate 2e-4 with cosine decay, 1 epoch (184 steps), batch 2 x 8 accumulation (effective 16), fp16, loss on the solution only.

**Inference by strength voting.** Scaling the adapter by s gives weights W + s(alpha/r)BA. We answer every puzzle at s = 0 (the base model), 0.25 and 1, three times each: once greedily and twice sampled at temperature 0.7. The most common of the nine answers is chosen; ties go to the lowest strength. The vote compares only the model's own ANSWER lines and never reads the puzzle. Total size is 1,738,007,552 parameters: 1,720,574,976 for the base model, with tied embeddings counted once, plus 17,432,576 for the unmerged adapter. `solve.py` uses vLLM, and falls back to plain transformers if vLLM fails. It saves after every pass and stops generating after 95 minutes, voting with the passes it has.

## 3. Local benchmark

430 puzzles, none of which appear in training: seen (160, kit dev set), harder (120, our generators at a higher level) and unseen (150, six types excluded from training: floors, dice, team selection, lamp toggling, number analogy, marble equations).

## 4. Results and ablations

| Model | Seen | Harder | Unseen | Objective | Tokens/puzzle |
|---|---|---|---|---|---|
| Untrained Qwen3-1.7B (s = 0) | 0.375 | 0.433 | 0.527 | 0.449 | 319 |
| Kit data only, s = 1 | 0.475 | 0.392 | 0.300 | 0.373 | 188 |
| Mixed data, s = 0.25 (Mac) | 0.375 | 0.367 | 0.460 | 0.404 | 203 |
| Mixed data, s = 0.375 (Mac) | 0.363 | 0.375 | 0.433 | 0.393 | 189 |
| Mixed data, s = 0.5 | 0.325 | 0.475 | 0.447 | 0.414 | 154 |
| Mixed data, s = 1 | 0.313 | 0.567 | 0.247 | 0.340 | 154 |

Voting, measured with the submitted `solve.py` engine (vLLM on Kaggle T4s):

| Method | Seen | Harder | Unseen | Objective | Tokens/puzzle |
|---|---|---|---|---|---|
| Untrained, 1 greedy answer | 0.400 | 0.458 | 0.527 | 0.465 | 328 |
| Untrained, 3 answers | 0.419 | 0.500 | 0.547 | 0.491 | 976 |
| s = 0, 0.25 and 1, 1 answer each | 0.463 | 0.508 | 0.520 | 0.499 | 710 |
| s = 0, 0.25 and 1, 2 answers each | 0.506 | 0.550 | 0.540 | 0.533 | 1359 |
| **s = 0, 0.25 and 1, 3 answers each (submitted)** | **0.488** | **0.583** | **0.567** | **0.546** | 2019 |

What we learned:

- **Broader data did not protect unseen types.** At full strength, harder accuracy rose from 0.433 to 0.567, but unseen accuracy fell from 0.527 to 0.247. The model trained on kit data alone did slightly better overall (0.373 against 0.340) and on unseen types (0.300 against 0.247). This contradicts our starting hypothesis.
- **Weakening the adapter did not fix it.** No single strength we tested beat the untrained model overall.
- **The models are complementary.** On harder puzzles, 27 were solved only by the fine-tuned model and 11 only by the untrained one. On unseen types it was 10 against 52. Voting uses both.
- **Mixing strengths and sampling both help.** One answer at each of three strengths matches or beats three answers from the untrained model alone (0.499 against 0.491) with fewer tokens. Three answers per strength reach 0.546, above the untrained model on every split.
- **Measurements are noisy.** The untrained model scored 0.449, 0.465 and 0.471 on three different inference engines, so differences of about 0.02 should not be over-read. An early estimate of the three-answer vote, combining Kaggle and Mac answers, gave 0.488.

## 5. Error analysis

At full strength the fine-tuned model got 275 of 430 puzzles wrong. In 254 of these it gave a complete, well-formatted but wrong answer. Only 21 were loops, cut-offs or format errors, so reasoning is the bottleneck, not format. We read a sample of the wrong answers and saw three recurring patterns:

- **Right method, one wrong step.** After "facing South, turn left" the model wrote West instead of East; every later position was then wrong.
- **Right rule, wrong application.** In a letter-code puzzle it found the shift of 2 correctly, then decoded N as C instead of P.
- **Familiar trick on the wrong puzzle.** Asked about 12 lamps toggled by 3 people, it used the perfect-squares shortcut, which only holds when there are as many people as lamps. This is over-specialisation, and it matches the fall in unseen accuracy.

The untrained model has a different weakness: 31 of its answers looped or hit the token limit, against 17 for the fine-tuned model.

## 6. Limitations

- We chose the voting method on the same benchmark we report, so its score is slightly optimistic. We did not test nine answers from the untrained model alone, so part of the final gain may come from the number of votes. With 430 puzzles, differences of a few points are within noise.
- The harder split uses the same generators as part of our training data, so it probably overstates accuracy on the hidden harder split.
- The unseen types are our own guess at what "unseen" means, with 25 puzzles each. We trained once, with one seed.
- The adapter strengths of 0.25 and 0.375 were tested on a Mac with MLX, the others on Kaggle T4s.

## 7. Compute

Kaggle T4 x2. The submitted adapter took 0.28 GPU hours (17 minutes on one T4). The kit-only ablation took about 0.37 GPU hours, and benchmarking about 2 GPU hours.

## 8. Disclosure

Base model: Qwen3-1.7B (Apache-2.0). Data: the starter kit and synthetic puzzles from our `gen.py`; no other datasets, and no puzzles written or labelled by a language model. Claude Code (an AI coding assistant) helped write the code and documentation and suggested parts of the approach.
