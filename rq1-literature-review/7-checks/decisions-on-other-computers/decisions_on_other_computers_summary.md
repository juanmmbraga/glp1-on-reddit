# Decisions on other computers: summary

The 150 papers of the model-choice test were screened again by both models, with the same prompts and settings. Decisions the same as in the original run (300 per computer): another RTX A6000 288, an NVIDIA A40 287, the author's MacBook Air M4 288.

| Computer | Same decisions, Gemma 4 12B (of 150) | Same decisions, gpt-oss-20b (of 150) | Include and exclude swapped | Papers whose outcome changed (of 150) |
|---|---|---|---|---|
| another RTX A6000 | 146 | 142 | 1 | 6 |
| an NVIDIA A40 | 144 | 143 | 1 | 4 |
| the author's MacBook Air M4 | 148 | 140 | 2 | 7 |

In all: 4 decisions swapped between include and exclude, and 17 of 450 outcomes changed (included, in doubt or excluded).

## Settings of each rerun

Runs on another machine with the same kind of card (RTX A6000) (model, build, Ollama version, settings):
- 2026-11-15 14:51:36: gemma4:12b, build 6114515d63c1, Ollama 0.40.3, 8 at a time, options {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 600, "num_thread": 3}, think False, 150 answers
- 2026-11-15 14:54:52: gpt-oss:20b, build f38aa0c53da5, Ollama 0.40.3, 8 at a time, options {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 4000, "num_thread": 3}, think low, 150 answers
Runs on a different kind of card (NVIDIA A40) (model, build, Ollama version, settings):
- 2026-11-15 11:49:00: gemma4:12b, build 6114515d63c1, Ollama 0.40.3, 8 at a time, options {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 600, "num_thread": 3}, think False, 150 answers
- 2026-11-15 11:53:04: gpt-oss:20b, build f38aa0c53da5, Ollama 0.40.3, 8 at a time, options {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 4000, "num_thread": 3}, think low, 150 answers
Runs on the author's computer (MacBook Air M4) (model, build, Ollama version, settings):
- 2026-11-15 13:57:59: gemma4:12b, build 6114515d63c1, Ollama 0.40.15, 1 at a time, options {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 600}, think False, 150 answers
- 2026-11-15 16:11:25: gpt-oss:20b, build f38aa0c53da5, Ollama 0.40.15, 1 at a time, options {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 4000}, think low, 150 answers
