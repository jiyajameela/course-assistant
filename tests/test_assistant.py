"""Run with:  python -m pytest -q   (or: python -m unittest discover -s tests)"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import core  # noqa: E402


class TempDbCase(unittest.TestCase):
    """Every test gets its own empty question log and no API key."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(os.environ, {"ASSISTANT_DB": str(Path(self._tmp.name) / "log.db")})
        self._env.start()
        os.environ.pop("ANTHROPIC_API_KEY", None)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class TestTextHelpers(unittest.TestCase):
    def test_scrub_removes_personal_data(self):
        text = core.scrub("mail me at jane.doe@example.com or +358 40 123 4567, student 1234567")
        self.assertNotIn("example.com", text)
        self.assertNotIn("123 4567", text)
        self.assertNotIn("1234567", text)
        self.assertIn("[email]", text)

    def test_chunking_follows_headings(self):
        chunks = core.chunk_markdown("# T\nintro\n\n## A\nalpha text\n\n## B\nbeta text", "x.md")
        self.assertEqual([c.heading for c in chunks], ["T", "A", "B"])
        self.assertEqual(chunks[1].text, "alpha text")

    def test_coverage_handles_inflection(self):
        chunk = core.Chunk("f.md", "Palautus", "Kaikki tehtävät palautetaan Moodlessa.")
        self.assertEqual(core.coverage("Missä palautan tehtävän?", [chunk]), 1.0)

    def test_coverage_is_low_for_foreign_topics(self):
        chunk = core.Chunk("f.md", "Grading", "The course is graded from 0 to 5.")
        self.assertLess(core.coverage("Will there be a hackathon on Mars?", [chunk]), 0.5)


class TestAsk(TempDbCase):
    def test_answers_from_the_right_passage(self):
        r = core.ask("data-analytics", "What happens if I submit an assignment late?")
        self.assertTrue(r["answered"])
        self.assertIn("10 percent", r["answer"])
        used = [c for c in r["citations"] if c["used"]]
        self.assertTrue(used and used[0]["source"] == "assignments.md")
        self.assertTrue(r["citations"][0]["used"], "used passages are listed first")

    def test_finnish_question_gets_finnish_answer(self):
        r = core.ask("data-analytics", "Voiko tehtävän palauttaa myöhässä?")
        self.assertTrue(r["answered"])
        self.assertIn("Myöhästyneestä", r["answer"])

    def test_refuses_when_materials_do_not_cover_it(self):
        r = core.ask("data-analytics", "Will there be a guest lecture from a company?")
        self.assertFalse(r["answered"])
        self.assertIsNone(r["answer"])
        self.assertFalse(any(c["used"] for c in r["citations"]))

    def test_does_not_leak_answers_across_courses(self):
        r = core.ask("web-dev", "What is the deadline for the data cleaning assignment?")
        self.assertFalse(r["answered"])

    def test_unknown_course_and_empty_question_are_rejected(self):
        with self.assertRaises(ValueError):
            core.ask("../etc", "hello")
        with self.assertRaises(ValueError):
            core.ask("data-analytics", "   ")

    def test_personal_data_never_reaches_the_log(self):
        core.ask("data-analytics", "Email me at jane.doe@example.com about the guest lecture?")
        with core._db() as conn:
            stored = [row["question"] for row in conn.execute("SELECT question FROM questions")]
        self.assertTrue(stored and all("example.com" not in q for q in stored))


class TestLlmPath(TempDbCase):
    QUESTION = "What happens if I submit an assignment late?"

    def setUp(self):
        super().setUp()
        os.environ["ANTHROPIC_API_KEY"] = "test-key"  # the LLM call itself is always mocked

    def test_llm_answer_is_used_and_citations_are_parsed(self):
        with mock.patch.object(core, "llm_answer", return_value="You lose 10% per day [2]."):
            r = core.ask("data-analytics", self.QUESTION)
        self.assertEqual(r["engine"], "llm")
        self.assertEqual([c["n"] for c in r["citations"] if c["used"]], [2])

    def test_model_declining_turns_into_a_refusal(self):
        with mock.patch.object(core, "llm_answer", return_value=None):
            r = core.ask("data-analytics", self.QUESTION)
        self.assertFalse(r["answered"])
        self.assertEqual(r["reason"], "model_declined")

    def test_technical_failure_falls_back_to_extractive(self):
        with mock.patch.object(core, "llm_answer", side_effect=ValueError("LLM answer had no citation")):
            r = core.ask("data-analytics", self.QUESTION)
        self.assertTrue(r["answered"])
        self.assertEqual(r["engine"], "extractive")

    def test_no_network_call_when_the_question_is_unsupported(self):
        with mock.patch.object(core, "llm_answer") as fake:
            core.ask("data-analytics", "Will there be a guest lecture from a company?")
        fake.assert_not_called()


class TestTeacherLog(TempDbCase):
    def test_similar_refusals_are_grouped_and_counted(self):
        for q in ["Will there be a guest lecture from a company?",
                  "Is there a guest lecture from a company?",
                  "Will a company give a guest lecture?",
                  "Can I use R instead of Python?"]:
            core.ask("data-analytics", q)
        clusters = core.unanswered_clusters("data-analytics")
        self.assertEqual(clusters[0]["count"], 3)
        self.assertIn("guest lecture", clusters[0]["representative"].lower())
        self.assertEqual(sum(c["count"] for c in clusters), 4)

    def test_stats(self):
        core.ask("data-analytics", "Is there a written exam?")
        core.ask("data-analytics", "Will there be a guest lecture from a company?")
        self.assertEqual(core.stats("data-analytics"), {"total": 2, "answered": 1, "unanswered": 1})

    def test_logs_are_per_course(self):
        core.ask("web-dev", "Will the course cover Kubernetes?")
        self.assertEqual(core.stats("data-analytics")["total"], 0)


class TestEvaluationRegression(unittest.TestCase):
    def test_dev_split_keeps_refusing_everything_unanswerable(self):
        import run_eval
        items = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
        dev = run_eval.score_all([i for i in items if i["split"] == "dev"])
        m = run_eval.metrics(dev, core.SCORE_THRESHOLD, core.COVERAGE_THRESHOLD)
        self.assertEqual(m["refusal_rate"], 1.0, m["leaked"])
        self.assertGreaterEqual(m["answer_rate"], 0.9, m["missed"])


class TestMcpAndFlask(TempDbCase):
    def test_mcp_server_exposes_the_tools(self):
        from mcp import Client
        from mcp_server import mcp

        async def run():
            async with Client(mcp) as client:
                names = {t.name for t in (await client.list_tools()).tools}
                result = await client.call_tool(
                    "ask_course_question", {"course_id": "data-analytics", "question": "Is there a written exam?"})
                return names, json.loads(result.content[0].text)

        names, answer = asyncio.run(run())
        self.assertEqual(names, {"list_courses", "search_course_materials",
                                 "ask_course_question", "list_unanswered_questions"})
        self.assertTrue(answer["answered"])

    def test_flask_routes(self):
        import app as web
        client = web.app.test_client()

        page = client.get("/?course=web-dev")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Web Application Development", page.data)

        ok = client.post("/api/ask", json={"course": "data-analytics", "question": "Is there a written exam?"})
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.get_json()["answered"])

        self.assertEqual(client.post("/api/ask", json={"course": "data-analytics", "question": " "}).status_code, 400)
        self.assertEqual(client.post("/api/ask", json={"course": "nope", "question": "hi"}).status_code, 404)
        self.assertEqual(client.post("/api/ask", json={"course": "data-analytics", "question": "x" * 501}).status_code, 400)
        self.assertEqual(client.get("/teacher/nope").status_code, 404)

    def test_teacher_page_escapes_student_input(self):
        import app as web
        client = web.app.test_client()
        client.post("/api/ask", json={"course": "data-analytics",
                                      "question": "<script>alert(1)</script> guest lecture from a company?"})
        html = client.get("/teacher/data-analytics").get_data(as_text=True)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;", html)


if __name__ == "__main__":
    unittest.main()
