"""Evaluate the "answer only if supported" decision.

    python eval/run_eval.py            # tune on dev, report on test
    python eval/run_eval.py --write    # also write docs/eval_results.md

Questions live in eval/questions.json. Each has a split ("dev" or "test"), a label
(answerable from the course materials or not) and, if answerable, the file(s) that
contain the answer. Thresholds are tuned on dev only; test is looked at once.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import core  # noqa: E402


def score_all(items):
    rows = []
    for item in items:
        info = core.assess(core.get_kb(item["course"]), item["q"])
        rows.append({
            **item,
            "score": info["score"],
            "cov": info["coverage"],
            "top3": [c.source for c, _ in info["hits"]],
        })
    return rows


def metrics(rows, t_score, t_cov):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def answered(r):
        return r["score"] >= t_score and r["cov"] >= t_cov

    answered_ok = sum(answered(r) for r in answerable)
    refused_ok = sum(not answered(r) for r in unanswerable)
    wrong = len(unanswerable) - refused_ok            # unanswerable questions that got an answer
    total_answered = answered_ok + wrong
    return {
        "answer_rate": answered_ok / len(answerable),         # answerable questions that were answered
        "refusal_rate": refused_ok / len(unanswerable),       # unanswerable questions that were refused
        "balanced": (answered_ok / len(answerable) + refused_ok / len(unanswerable)) / 2,
        "unsupported_share": wrong / total_answered if total_answered else 0.0,  # of all answers given
        "missed": [r["q"] for r in answerable if not answered(r)],
        "leaked": [r["q"] for r in unanswerable if answered(r)],
    }


def retrieval(rows):
    answerable = [r for r in rows if r["answerable"]]
    top1 = sum(r["top3"][0] in r["sources"] for r in answerable) / len(answerable)
    top3 = sum(any(s in r["sources"] for s in r["top3"]) for r in answerable) / len(answerable)
    return top1, top3


def tune(dev):
    best, best_key = [], None
    for t_score in np.round(np.arange(0.0, 0.61, 0.01), 2):
        # Exact fractions: a question with 2 of 3 words covered scores 0.6667, not 0.67.
        for t_cov in (0, 1 / 4, 1 / 3, 1 / 2, 3 / 5, 2 / 3, 3 / 4, 4 / 5, 1.0):
            m = metrics(dev, t_score, t_cov)
            key = (round(m["balanced"], 6), round(m["refusal_rate"], 6), round(m["answer_rate"], 6))
            if best_key is None or key > best_key:
                best, best_key = [(float(t_score), float(t_cov))], key
            elif key == best_key:
                best.append((float(t_score), float(t_cov)))
    best.sort()
    return best[len(best) // 2], len(best)  # the median of the optimal region, not its edge


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write docs/eval_results.md")
    args = parser.parse_args()

    items = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    dev = score_all([i for i in items if i["split"] == "dev"])
    test = score_all([i for i in items if i["split"] == "test"])

    (t_score, t_cov), region = tune(dev)
    d, t = metrics(dev, t_score, t_cov), metrics(test, t_score, t_cov)
    always_dev, always_test = metrics(dev, 0, 0), metrics(test, 0, 0)
    top1, top3 = retrieval(dev + test)

    lines = [
        "# Evaluation results",
        "",
        f"Questions: {len(dev)} dev, {len(test)} test "
        f"({sum(r['answerable'] for r in dev + test)} answerable, "
        f"{sum(not r['answerable'] for r in dev + test)} not answerable from the materials).",
        f"Thresholds tuned on dev only: similarity >= {t_score:.2f}, coverage >= {t_cov:.2f} "
        f"(median of {region} equally good combinations).",
        "",
        "| System | Split | Answerable questions answered | Unanswerable questions refused | Share of answers that were unsupported |",
        "|---|---|---|---|---|",
        f"| Plain RAG, always answers | dev | {pct(always_dev['answer_rate'])} | {pct(always_dev['refusal_rate'])} | {pct(always_dev['unsupported_share'])} |",
        f"| Plain RAG, always answers | test | {pct(always_test['answer_rate'])} | {pct(always_test['refusal_rate'])} | {pct(always_test['unsupported_share'])} |",
        f"| This system | dev | {pct(d['answer_rate'])} | {pct(d['refusal_rate'])} | {pct(d['unsupported_share'])} |",
        f"| This system | test | {pct(t['answer_rate'])} | {pct(t['refusal_rate'])} | {pct(t['unsupported_share'])} |",
        "",
        f"Retrieval on answerable questions: the right file is ranked first for {pct(top1)} and in the top 3 for {pct(top3)}.",
        "",
        "Test questions the system got wrong:",
        "",
    ]
    wrong = [f"- missed (answerable but refused): {q}" for q in t["missed"]] + \
            [f"- leaked (not answerable but answered): {q}" for q in t["leaked"]]
    lines += wrong or ["- none"]
    lines += [
        "",
        "Caveat: the questions and the course materials were written by the same person, the set is small, "
        "and both courses are synthetic. Treat the numbers as a sanity check of the method, not as a benchmark.",
    ]
    report = "\n".join(lines)
    print(report)
    print(f"\nSuggested constants for core.py: SCORE_THRESHOLD = {t_score:.2f}, COVERAGE_THRESHOLD = {t_cov:.2f}")
    if args.write:
        out = ROOT / "docs" / "eval_results.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
