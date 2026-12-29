# Video script (target 2:40, limit 3:00)

**0:00-0:20 | Title slide.** "We are Team Horcrux. The task: make a model under 2 billion parameters solve logic puzzles, including types it has never seen."

**0:20-0:50 | Kit baseline: 0.245 untrained, 0.213 fine-tuned.** "The organisers' own baseline shows the catch. Fine-tuning on the given data makes the overall score worse, because the model loses ground on new puzzle types. Unseen puzzles carry the most weight, so we designed around them."

**0:50-1:30 | Show gen.py and one knights-and-knaves puzzle.** "First, breadth. We wrote generators for 22 new puzzle types and 5 harder variants. Code computes every answer, and each puzzle has a short worked solution that teaches a method, like testing every case or tracking state step by step."

**1:30-1:55 | Diagram: base + s x adapter.** "Second, we control how strongly the fine-tuning applies. We test 50 and 100 percent strength, and choose using a benchmark that includes six puzzle types the model never trained on."

**1:55-2:25 | Results table.** "[TBD: read the untrained, kit-only and final scores, and say plainly what worked and what did not]"

**2:25-2:40 | Terminal: solve.py running, validator printing VALID.** "It uses one generation per puzzle, runs offline, and trains on free Kaggle GPUs. Thank you."
