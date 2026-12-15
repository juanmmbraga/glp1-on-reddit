# 3. Abstract screening

Gemma 4 12B and gpt-oss-20b read the title of every paper, and its abstract where there was one, and answered three criteria (Appendix A-D). 465 papers had no abstract. A paper that both models included was included, a paper that both excluded was excluded, and every other paper was in doubt and went to the full-text screening.

Scripts, in running order:

1. `scripts/screen_abstracts.py` asks a model about each paper, with the settings of `scripts/screen_abstracts.yaml` and the instructions of `scripts/glp1_on_social_media_prompt.txt` (Figure 10). `scripts/screen_abstracts_on_rented_gpu.sh` runs it on a rented GPU.
2. `scripts/combine_model_decisions.py` combines the two models' answers into a decision.

Results:

- `results/abstract_decisions.csv`: every paper with both models' answers and its status (`included_on_abstract`, `in_doubt`, `excluded_on_abstract`). `audited` marks the 50 excluded papers that the author checked.
- `results/model_answers/`: each model's answer for each paper.
- `results/abstract_audit.csv`: the 50 audited papers, with the author's answer.
- `results/counts.csv`: the counts of Figure 1 for this step.
- `results/run_summary.csv`: one row per recorded run, with the model, its build and the settings. The original records are in `results/run_records/`.

## Choosing the models

Ten models answered the same 150 papers. Of the pairs considered, the one with the best agreement with reference labels was chosen. The two largest models were left out for their running cost (Appendix B, Tables XIII to XV). The reference labels came from Claude Opus 5.5, as the appendix says.

- `choosing-the-models/test_set_ids.csv` and `test_set_texts.csv`: the 150 papers (abstracts not shared).
- `choosing-the-models/reference_labels.csv`: two readings of 473 candidate papers, from which the reference labels of the 150 come.
- `choosing-the-models/model_answers/`: the ten models' answers. `screening_decision` is the decision the scores use.
- `choosing-the-models/model_choice.py` with `model_choice.yaml`: scores every model and every pair.
