# Video script (target: 3:00 exactly, so it fits both "at most 3 minutes" and "3-5 minutes")

**0:00-0:20 | Title slide.** "We are Team Horcrux. The task: make a model under 2 billion parameters solve logic puzzles, including types it has never seen."

**0:20-0:45 | The problem. Kit baseline: 0.245 untrained, 0.213 fine-tuned.** "The organisers' own baseline shows the catch. Fine-tuning makes the overall score worse, because the model loses ground on new puzzle types."

**0:45-1:20 | Unique feature 1: our data. Show gen.py and one knights-and-knaves puzzle.** "We wrote generators for 22 new puzzle types and 5 harder variants. Code computes every answer, and each puzzle comes with a short worked solution."

**1:20-1:50 | What we found. Table: untrained 0.449, ours alone 0.340 (first benchmark).** "On our own 430-puzzle test, training alone was not enough. The trained model got better at harder puzzles, from 43 to 57 percent, but fell from 53 to 25 percent on unseen types. So each model was good at different things."

**1:50-2:25 | Unique feature 2: voting. Diagram: one base model, adapter at 0, 25 and 100 percent, then a vote.** "So we kept both. The same small model answers each puzzle at three adapter strengths, three times each, and the most common answer wins. With three tries at each strength, our score rose from 0.465 to 0.546, better on every split."

**2:25-2:45 | Demo: solve.py output, then the validator printing VALID.** "Here it is solving puzzles, fully offline and in the required format."

**2:45-3:00 | Why it matters.** "One small model, 1.74 billion parameters in total, trained in 17 minutes on a free Kaggle GPU, with data anyone can regenerate from our code. Thank you."
