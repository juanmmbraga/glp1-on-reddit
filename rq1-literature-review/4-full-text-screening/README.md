# 4. Full-text screening

The 286 papers in doubt were looked for in full text, and 157 were found. The two models read them (the first 40,000 characters), and the author settled the papers on which they disagreed (Appendix A-F). A paper with no full text was counted as not retrieved.

The step has three parts.

**[`1-getting-the-full-texts`](1-getting-the-full-texts).** The three `pass` scripts download the texts, and the other scripts record what was found and how.

- `full_text_search.csv`, `full_text_search_selected_papers.csv` and `copies_found_by_web_search.csv`: where each text was looked for and what was found.
- `pdf_of_each_paper.csv`: the files located and their checks.
- `why_not_retrieved.csv`: the recorded reason for 62 papers whose text could not be obtained. Other attempts are in `full_text_search.csv`.

**[`2-reading-the-pdfs`](2-reading-the-pdfs).** `extract_text_from_pdfs.py` turns each PDF into text, with optical character recognition (OCR) where a page has no text layer. `check_pdf_matches_paper.py` flags PDFs that may not be the whole paper, and `count_ocr_pages.py` counts the pages that needed OCR.

- `pdf_matches_paper.csv` and `ocr_page_counts.csv`: the results of these two checks.

**[`3-screening`](3-screening).** `screen_full_texts.py` runs the two models, two scripts list the disagreements for the author, and `select_papers_after_full_text.py` gives the outcome of each paper. `count_terms_beyond_cut.py` counts drug names and platform words before and after the 40,000-character cut.

- `answers_gemma4_12b.jsonl` and `answers_gpt_oss_20b.jsonl`: each model's answer for the 157 papers read.
- `fulltext_run_gemma4_12b_off.json` and `fulltext_run_gpt_oss.json`: the settings of the two runs.
- `papers_in_doubt.csv`: the outcome of all 286 papers, with the models' and the author's answers where there are any.
- `author_decisions_on_disagreements.csv`: the author's decision and reasoning on each disagreement.
- `cut_term_counts.csv`: the counts before and after the cut.
- `selected_papers.csv`: the 173 selected papers.
- `counts.csv`: the counts of Figure 1 for this step.
