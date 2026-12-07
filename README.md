# Course Assistant: a teaching assistant that knows when to say "I don't know"

A small Flask app that answers students' questions **only from their course's own materials**, cites the passage it used, and **refuses when the materials do not cover the question**. Every refusal is logged anonymously, and a teacher view groups the recurring ones, so the refusals show where the course materials need fixing.

Prototype for the Metropolia AI student assistant assignment. The two courses in `courses/` are synthetic; they are not real Metropolia courses.

| Student view | Teacher view |
|---|---|
| ![Student view](docs/screenshot-student.png) | ![Teacher view](docs/screenshot-teacher.png) |


## The problem
Students ask the same practical questions again and again, about deadlines, late policy, grading, and tools, and the answers are often scattered across course pages or buried in email threads. So they ask the teacher, but the reply can leave them more confused, and many are shy and do not want to ask at all, so they simply stay confused. A general chatbot sounds confident even when the course never said it, which makes this worse rather than better. I found no Metropolia assistant for enrolled students' course-level questions. The published AI tools (blog post) cover outside learners (OpintoHain), foresight, grant writing, curriculum, and Moodle assignment generation, but nothing that answers an enrolled student from their own course materials.

## The solution
Course Assistant answers students only from their own course materials, cites the passage it used, and refuses when the materials do not cover the question. Students get a clear answer without waiting for a teacher or feeling shy about asking, and because every answer is grounded in the course files, it cannot sound confident about something the course never said.

The refusal is the key design choice. Uncovered questions are logged anonymously with personal data removed, and a teacher view groups similar refusals and points at the closest file, so teachers see exactly what is missing and can add it. The same mechanism that protects students from wrong answers gives teachers a concrete list of gaps to fill.

## Run it

Tested with Python 3.13, Flask 3.1 and MCP SDK 2.3. It uses only basic Flask features from the 2.3 quickstart.

```bash
pip install -r requirements.txt
python app.py                  # http://127.0.0.1:5000
python -m pytest -q            # 21 tests
python eval/run_eval.py        # evaluation (add --write to refresh docs/eval_results.md)
python demo_mcp_client.py      # talks to the MCP server over stdio
```

It works fully offline. If `ANTHROPIC_API_KEY` is set, supported questions are answered by an LLM that may use only the retrieved passages and must cite them (`ASSISTANT_MODEL` overrides the model name). **The LLM path is covered by mocked tests only; I have not run it against the live API.**

## How it works

```
 browser ──► Flask (app.py) ──► MCP tool calls ──► mcp_server.py ──► core.py
                                                                       │
                              course files (markdown) ─► chunks ─► hybrid TF-IDF index
                                                                       │
        question ─► scrub personal data ─► retrieve top 3 passages ─► two confidence signals
                                                                       │
                                  both pass ──► answer + citations     │
                                  either fails ──► refuse + log gap ◄──┘
```

1. **Chunking.** Each markdown file is split by heading, so a citation is a file plus a section.
2. **Retrieval.** Hybrid TF-IDF: character n-grams (robust to Finnish inflection and typos) plus word stems (IDF can weight a rare word like "late"). The score is the 50/50 average of the two cosine similarities. I added the stem half after a failure on a dev question: with n-grams alone, the "Late submissions" section ranked below an FAQ heading that shared the word "submit".
3. **Two signals decide.** Similarity of the best passage, and *keyword coverage*: the share of the question's content words found in the retrieved passages. Both must clear a threshold. Similarity alone accepts off-topic questions that happen to share common words.
4. **Answer.** Offline: the one or two sentences across all retrieved passages with the highest IDF-weighted word overlap. With an API key: an LLM constrained to the passages, which must reply `NOT_COVERED` if they don't contain the answer.
5. **Log.** A refused question is stored with email addresses, phone numbers and ID-like numbers removed and no user identifier. The teacher view groups similar refusals (cosine over content-word stems) and points at the closest file.

### Why MCP

`mcp_server.py` exposes the assistant as four tools: `list_courses`, `search_course_materials`, `ask_course_question`, `list_unanswered_questions`. The Flask UI uses them as an MCP client (in-process), so the web app is just one client of the knowledge base. Any other MCP client can use the same server, for example Claude Desktop:

```json
{"mcpServers": {"course-assistant": {"command": "python", "args": ["/absolute/path/to/mcp_server.py"]}}}
```

`list_unanswered_questions` returns student questions, so a real deployment needs authentication in front of it. Here it is open, as is the teacher page.

## Evaluation

`eval/questions.json` has 40 questions (25 answerable from the materials, 15 not), split into dev (used to choose the two thresholds) and test (held out). Full report: [docs/eval_results.md](docs/eval_results.md).

| System | Split | Answerable questions answered | Unanswerable questions refused | Answers that were unsupported |
|---|---|-------------------------------|---|-------------------------------|
| Plain RAG, always answers | test | 100%                          | 0% | 37%                           |
| This system | dev | 100%                          | 100% | 0%                            |
| This system | test | 83%                           | 86% | 9%                            |

Retrieval puts the right file first for 88% of answerable questions and in the top 3 for 100%.

**Read these numbers with care.** The questions and the materials were written by the same person, the set is small, and both courses are synthetic. I also saw the test results before the final configuration: I first found a rounding bug in my threshold grid (0.67 vs 2/3) after looking at test, and later changed retrieval because of a *dev* failure. The test split is therefore not perfectly untouched. It is a sanity check of the method, not a benchmark.

The test errors are informative: "What is the deadline for the Flask lab assignments?" asked about the wrong course gets answered, because most of its words ("deadline", "assignments") appear in the materials and only "Flask" is missing. Keyword coverage treats all words equally.

## Limitations

- **Offline answers are extractive.** It cannot do arithmetic or combine facts: asked which grade 75% gives, it returns the grade-1 threshold, not "grade 3". The LLM mode is meant to fix this (untested live, see above).
- **Lexical retrieval.** It matches words, not meaning. A paraphrase with different vocabulary can miss.
- **Clustering is imperfect.** "Is R allowed instead of Python for the assignments?" is not grouped with "Can I use R instead of Python?" (visible in the teacher screenshot).
- **No authentication**, a single SQLite file and the Flask development server: fine for a prototype, not for deployment.
- **Materials are plain markdown.** No PDF or Moodle import.
- English and Finnish are exercised by the demo data; other languages are untested.

## Next steps I would try

- Learn the refuse/answer decision from features (similarity, coverage, margin to the second-best passage) with a small classifier instead of two hand-tuned thresholds.
- Add an entailment check of the final answer against its passages, as Jill Watson does.
- Weight rare, specific words (like "Flask") more in the coverage signal.

## Layout

```
app.py             Flask UI and JSON API (MCP client)
mcp_server.py      MCP server: the four tools
core.py            chunking, retrieval, decision, answer, question log
courses/           synthetic demo courses (markdown + course.json)
eval/              labelled questions and the evaluation script
tests/             unit, MCP and Flask tests
scripts/           screenshot generator
docs/              screenshots and evaluation report
```
