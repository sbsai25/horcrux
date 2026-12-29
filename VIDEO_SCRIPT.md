# Video script (target: 3:00 exactly, so it fits both "at most 3 minutes" and "3-5 minutes")

**0:00-0:20 | Title slide.** "We are Team Horcrux. The task: make a model under 2 billion parameters solve logic puzzles, including types it has never seen."

**0:20-0:50 | Merit. Kit baseline: 0.245 untrained, 0.213 fine-tuned.** "The organisers' own baseline shows the catch. Fine-tuning on the given data makes the overall score worse, because the model loses ground on new puzzle types. Unseen puzzles carry the most weight, so we designed around them."

**0:50-1:30 | Unique feature 1: breadth. Show gen.py and one knights-and-knaves puzzle.** "We wrote generators for 22 new puzzle types and 5 harder variants. Code computes every answer, and each puzzle has a short worked solution that teaches a method, like testing every case or tracking state step by step."

**1:30-1:55 | Unique feature 2: adapter strength. Diagram: base + s x adapter.** "We also control how strongly the fine-tuning applies. We test 50 and 100 percent strength, and choose using a benchmark that includes six puzzle types the model never trained on."

**1:55-2:25 | Results table.** "[TBD: read the untrained, kit-only and final scores, and say plainly what worked and what did not]"

**2:25-2:45 | Demo: solve.py running, then the validator printing VALID.** "Here it is solving puzzles. It uses one generation per puzzle, runs fully offline, and writes the output in the required format."

**2:45-3:00 | Why it matters.** "So the selling points are simple: a small model, trained on free Kaggle GPUs, with data anyone can regenerate from our code. Thank you."
