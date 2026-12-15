# GLP-1 Drug Communities on Reddit: A Literature Review and an Analysis of Their Growth, Posts and Replies

This repository accompanies the undergraduate [thesis](https://monografias.dcc.ufmg.br/monografia/glp-1-drug-communities-on-reddit/) of Juan Braga, advised by Prof. Ana Paula Couto da Silva. The thesis was written in 2026 at the Department of Computer Science of the Federal University of Minas Gerais (UFMG), Brazil.

GLP-1 drugs, such as semaglutide (sold as Ozempic and Wegovy) and tirzepatide (sold as Mounjaro and Zepbound), are used to treat type 2 diabetes and obesity. Many Reddit communities are named after them. The thesis asks three questions: what research has studied about these drugs on social media, how the communities grew from 2021 to 2026 and what they discuss, and how they respond to posts. It combines a literature review with analyses of a dataset of about 14 million Reddit posts and comments.

The [appendices](appendices.pdf) of the thesis are in this repository. They give the details of the methods, the versions of the models, and additional tables and checks. The sources they cite are listed at the end of the thesis.

> [!NOTE]
> This repository is still being completed. The literature review (RQ1) and the drug table are here. The Reddit analyses (RQ2 and RQ3), the reports of the AI research tools, the list of models and the counts behind the remaining tables and figures will be added later, including the IDs of the Reddit posts and comments analysed. The link to the thesis will open when the department publishes it.

## Contents

| Question | Sections of the thesis | Folder |
|---|---|---|
| RQ1. What has research studied about GLP-1 drugs on social media, and what is missing? | III-A, IV-A, Appendices A, B and C | [`rq1-literature-review`](rq1-literature-review) |
| Background: the GLP-1 drugs and their approvals | III-B1, Appendix E (Table XX) | [`glp1-drug-table`](glp1-drug-table) |

Each folder has its own README. The README of `rq1-literature-review` gives the file behind each table and figure of the review.

## Sharing and licence

The abstracts and full texts of the reviewed papers belong to their publishers and are not shared. Nor are the texts of Reddit posts and comments, or account IDs. Where a table held such text, the cell holds a placeholder such as "[abstract not shared]".

The code is licensed under the [MIT Licence](LICENSE), and the tables and text under [CC BY 4.0](LICENSE-DATA). The paper records come from eight databases, whose terms still apply to them. Records from the Semantic Scholar Open Data Platform and from CORE are credited to Kinney et al. (2023) and Knoth et al. (2023). The saved ANVISA pages are not covered by these licences.
