# RQ1: the literature review

The review searched eight databases of scientific papers for studies of GLP-1 drugs on social media and web searches. Two open-weight language models, Gemma 4 12B and gpt-oss-20b, screened every paper against the criteria, first on its title and abstract, where there was one, and then, for the papers still in doubt, on the full text, where one was found. The author settled the disagreements and removed some papers on reading. The method is in Section III-A of the thesis and in Appendices A to C.

The folders follow the review's steps and Figure 1 of the thesis:

1. [`1-search`](1-search): the searches.
2. [`2-clean-and-filter`](2-clean-and-filter): duplicates merged and records that are not research papers removed.
3. [`3-abstract-screening`](3-abstract-screening): the screening on titles and abstracts, and the test that chose the two models.
4. [`4-full-text-screening`](4-full-text-screening): the search for full texts and the screening on them.
5. [`5-describing-the-core`](5-describing-the-core): the form filled for each paper, the map of the core and the reading of the Reddit studies.
6. [`6-author-review`](6-author-review): the papers the author removed on reading, and the final core.
7. [`7-checks`](7-checks): the checks of the review as a whole.

The scripts keep their original paths, and some need texts that the reader must obtain.

## Where to find each result of the review

| Result in the thesis | Folder | File |
|---|---|---|
| Figure 1, the review step by step | [`7-checks/figure-1-numbers`](7-checks/figure-1-numbers) | `figure1_numbers.csv` |
| Table VIII and Figure 9, the databases and the query | [`1-search`](1-search) | `search_record.csv`, `search.yaml`, column `found_by` of `glp1_on_social_media.csv` |
| Table X, the sources of missing abstracts | [`1-search`](1-search) | `search.py`, column `abstract_source` of `glp1_on_social_media.csv` |
| The check of the abstract field (Appendix A-B) | [`7-checks/abstract-field-check`](7-checks/abstract-field-check) | `abstract_field_check.csv` |
| Table XI, the records removed as not research papers | [`2-clean-and-filter`](2-clean-and-filter) | `glp1_on_social_media_removed.csv` |
| Figure 10, the instructions given to the models | [`3-abstract-screening/scripts`](3-abstract-screening/scripts) | `glp1_on_social_media_prompt.txt` |
| Table XII, the model settings | [`3-abstract-screening/results`](3-abstract-screening/results), [`4-full-text-screening/3-screening`](4-full-text-screening/3-screening) | `run_summary.csv`, the two `fulltext_run` files |
| The screening on titles and abstracts (Appendix A-D) | [`3-abstract-screening/results`](3-abstract-screening/results) | `abstract_decisions.csv` |
| The audit of 50 excluded papers (Appendix A-E) | [`3-abstract-screening/results`](3-abstract-screening/results) | `abstract_audit.csv` |
| Tables XIII to XV, the choice of the two models (Appendix B) | [`3-abstract-screening/choosing-the-models`](3-abstract-screening/choosing-the-models) | `test_set_ids.csv`, `model_answers/`, `model_choice.py` |
| The screening on full texts and the 173 selected papers (Appendix A-F) | [`4-full-text-screening/3-screening`](4-full-text-screening/3-screening) | `papers_in_doubt.csv`, `selected_papers.csv` |
| The papers removed on reading and the core of 140 papers | [`6-author-review`](6-author-review) | `removed_papers.csv`, `core_papers.csv` |
| Table XVI, themes and platforms of the core | [`5-describing-the-core/1-filling-the-form`](5-describing-the-core/1-filling-the-form) | `form_gemma4_31b.csv`, `themes_gemma4_31b.csv` |
| Figure 11, the map of the core and the choice of its model | [`5-describing-the-core/2-mapping-the-papers`](5-describing-the-core/2-mapping-the-papers) | `map_of_core.csv`, `embedding_comparison.csv` |
| Table I, the 26 Reddit studies | [`5-describing-the-core/3-reading-the-reddit-studies`](5-describing-the-core/3-reading-the-reddit-studies) | `reddit_studies.csv` |
| The key studies (Sections III-A and IV-A) | [`7-checks/key-studies`](7-checks/key-studies) | `key_studies_summary.md` |
| The reruns on other computers | [`7-checks/decisions-on-other-computers`](7-checks/decisions-on-other-computers) | `decisions_on_other_computers_summary.md` |

## The words used

- **In doubt**: a paper that the two models did not both include or both exclude on its abstract. It went on to the full-text screening.
- **Selected**: the 173 papers included after screening, 162 on the abstract and 11 on the full text.
- **Core**: the 140 selected papers left after the author's reading. 124 of them have a full text.

Only the thesis topic (`glp1_on_social_media`) is shared. Some scripts also refer to other topics.
