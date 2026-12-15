# 2. Clean and filter

`clean_and_filter.py` merged the records that describe the same paper and removed the records that are not research papers, with the rules of `clean_and_filter.yaml` (Appendix A-C).

- `glp1_on_social_media_papers.csv`: the 6,299 papers that went to the screening, with two flags, `title_rule` and `near_miss`, that marked the candidates for the model-choice test.
- `glp1_on_social_media_removed.csv`: the 1,964 records removed, with the reason.
- `counts.csv`: the totals before and after cleaning.
