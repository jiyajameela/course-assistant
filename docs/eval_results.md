# Evaluation results

Questions: 21 dev, 19 test (25 answerable, 15 not answerable from the materials).
Thresholds tuned on dev only: similarity >= 0.28, coverage >= 0.60 (median of 12 equally good combinations).

| System | Split | Answerable questions answered | Unanswerable questions refused | Share of answers that were unsupported |
|---|---|---|---|---|
| Plain RAG, always answers | dev | 100% | 0% | 38% |
| Plain RAG, always answers | test | 100% | 0% | 37% |
| This system | dev | 100% | 100% | 0% |
| This system | test | 75% | 86% | 10% |

Retrieval on answerable questions: the right file is ranked first for 88% and in the top 3 for 100%.

Test questions the system got wrong:

- missed (answerable but refused): What tools and software do we use in the course?
- missed (answerable but refused): Can I use ChatGPT to write code for my assignment?
- missed (answerable but refused): How long until I get feedback on my assignments?
- leaked (not answerable but answered): What is the deadline for the Flask lab assignments?

Caveat: the questions and the course materials were written by the same person, the set is small, and both courses are synthetic. Treat the numbers as a sanity check of the method, not as a benchmark.
