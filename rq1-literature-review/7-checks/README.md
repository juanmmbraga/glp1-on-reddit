# 7. Checks

Four checks measure the review without changing it. Each has its own folder, with its script and its results.

**[`abstract-field-check`](abstract-field-check).** A small model, Gemma 4 E4B, read every abstract and judged whether it was really an abstract (Appendix A-B). The check changed no decision.

- `check_abstracts.py`: the check.
- `abstract_field_check.csv`: the model's answer for each abstract. 1,226 of the 5,834 texts were judged not to be abstracts.

**[`key-studies`](key-studies).** Three AI research tools were asked to name the key studies of the topic, and the studies they named were looked for in the databases and in the review's results (Sections III-A and IV-A). The review found 46 of the 51 studies found in a database. `check_key_studies.py` asks the databases live, so later answers may differ, and the CSV is the record.

- `key_studies_check.csv`: each study, the tools that named it, whether it was found in a database, and where the review placed it.
- `key_studies_summary.md`: the counts.

**[`decisions-on-other-computers`](decisions-on-other-computers).** Both models screened the 150 papers of the model-choice test again on three other computers, with the same prompts and model settings.

1. `rerun_1_on_mac.sh`: runs the models on the author's computer.
2. `rerun_2_compare_decisions.py`: compares the decisions.

`decisions_on_other_computers.csv` gives each paper's decision in the original run and in each rerun, and `decisions_on_other_computers_summary.md` gives the counts and the settings of each rerun.

**[`figure-1-numbers`](figure-1-numbers).** `figure1_numbers.py` computes the numbers of Figure 1 from the files of this repository and stops if a step does not add up. It compares them with `figure1_numbers.csv`, which gives each box of the figure, its number and the file it comes from (`--write` rewrites that file). The figure itself was drawn by hand from these numbers.
