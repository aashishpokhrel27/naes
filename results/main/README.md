# Main evaluation results

Measured outputs from the clean-copy evaluation, using the scratch NegSplit
checkpoint and OpenAI/LAION CLIP ViT-B/32. These are measured results, not
expected values substituted from the manuscript. Cited third-party methods
in the paper are not rerun here.

- [MCQ execution log](mcq.log) and [MCQ results](mcq.csv).
- [OpenAI retrieval log](retrieval_openai.log) and [results](retrieval_openai.csv).
- [LAION retrieval log](retrieval_laion.log) and [results](retrieval_laion.csv).
- [Manuscript comparison](comparison/comparison.md), with every differing cell.

The comparison covers the matched CLIP and NAES rows in the main MCQ and
retrieval tables (`tab:mcq` and `tab:retrieval`, Tables 2 and 3 in this manuscript).
Matching means equality at the manuscript's one-decimal precision.
Original-caption retrieval values appear in both matched CLIP and NAES rows.

| Task | Matching cells |
|---|---:|
| MCQ | 41/48 |
| Retrieval | 29/32 |

The remaining displayed differences are 0.1 percentage point in this run.
Logs retain measured scores and progress; local filesystem paths and usernames
are redacted. Source/published hashes and the manuscript hash are recorded in
[provenance.json](provenance.json). The manuscript and original outputs are unchanged.
