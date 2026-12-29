"""Packs gen.py and pipeline.py into one self-contained Kaggle notebook."""
import json, sys
FAST = "--fast" in sys.argv
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
cells = [md("# Small Brain, Big Reasoning: training run\nAccelerator: **GPU T4 x2**. Attach the starter kit and **Qwen 3 / transformers / 1.7b**, then *Save Version > Save & Run All*."),
         code("%%writefile /kaggle/working/gen.py\n" + open("gen.py").read()),
         code("%%writefile /kaggle/working/pipeline.py\n" + open("pipeline.py").read()),
         code("import os, subprocess, sys\n" + ("os.environ['FAST'] = '1'\n" if FAST else "") + "p = subprocess.Popen([sys.executable, '-u', '/kaggle/working/pipeline.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
              "for line in p.stdout:\n    print(line, end='', flush=True)\nassert p.wait() == 0, 'pipeline failed'")]
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 5}, open("train_kaggle_fast.ipynb" if FAST else "train_kaggle.ipynb", "w"), indent=1)
