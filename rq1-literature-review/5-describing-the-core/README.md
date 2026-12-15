# 5. Describing the core

The core is described in three parts. The numbered scripts run in the order of their numbers.

**[`1-filling-the-form`](1-filling-the-form).** A model filled a fixed form for each core paper with a full text, and answered a yes-or-no question for each theme (Appendix C, Table XVI).

The form was filled twice. The first run, by Gemma 4 12B on 137 papers (`form_gemma4_12b.csv`, `themes_gemma4_12b.csv`), formed the reading sets and gave the labels used to choose the map's model. The second run, by Gemma 4 31B on the final 124 papers (`form_gemma4_31b.csv`, `themes_gemma4_31b.csv`), gives the numbers of Appendix C. It was made by the `gemma31` scripts of part 3.

`make_reading_sets.py` uses the platforms of the form to make the reading sets: `reading_set_reddit.csv` (26 papers) and `reading_set_google_trends.csv` (25 papers).

**[`2-mapping-the-papers`](2-mapping-the-papers).** Embedding models were compared on how well they grouped similar papers. Qwen3-Embedding 4B, among the best, placed the papers on the map (Appendix C, Figure 11).

- `embedding_comparison.csv`: the 34 options compared and their scores.
- `map_of_core.csv`: the position and group of each of the 124 papers.

**[`3-reading-the-reddit-studies`](3-reading-the-reddit-studies).** Gemma 4 31B, run on a rented GPU, filled a reading card for each of the 26 Reddit studies, with quotes from the paper as evidence, and a script checked that each quote is in the paper. The instructions are in `reddit_card_prompt.txt`. The author shortened the cards into the rows of Table I by hand.

- `reddit_studies.csv`: the rows of Table I, which `reddit_draw_table.py` draws.
- `reddit_quote_check.csv`: the result of the check for each quote. 460 of the 462 quotes were found in the paper.
