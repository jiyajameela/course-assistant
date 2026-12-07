"""MCP server that exposes the course assistant as tools.

Any MCP client can use these tools: the Flask app in this repo (app.py), Claude Desktop,
an IDE assistant, or a script. Run it standalone over stdio with:

    python mcp_server.py

Note: list_unanswered_questions returns student questions. Over local stdio that is fine for a
prototype; a real deployment must put authentication in front of the teacher-only tools.
"""
from mcp.server.mcpserver import MCPServer

import core

mcp = MCPServer(
    "course-assistant",
    instructions=(
        "Answers student questions strictly from a course's own materials. "
        "ask_course_question refuses when the materials do not contain the answer; "
        "relay that refusal instead of guessing."
    ),
)


@mcp.tool()
def list_courses() -> list[dict]:
    """List the courses whose materials are available (id and name)."""
    return core.list_courses()


@mcp.tool()
def search_course_materials(course_id: str, query: str, top_k: int = 3) -> list[dict]:
    """Return the most similar passages of a course's materials, with similarity scores.
    Use this to look something up; it never refuses and does not judge whether the passage answers."""
    hits = core.get_kb(course_id).search(core.scrub(query), max(1, min(top_k, 10)))
    return [
        {"source": c.source, "heading": c.heading, "text": c.text, "score": round(s, 3)}
        for c, s in hits
    ]


@mcp.tool()
def ask_course_question(course_id: str, question: str) -> dict:
    """Answer a student question from the course materials with citations, or refuse when the
    materials do not cover it. Refused questions are logged (anonymously) for the teacher."""
    return core.ask(course_id, question)


@mcp.tool()
def list_unanswered_questions(course_id: str, limit: int = 10) -> dict:
    """Teacher view: recurring questions the assistant had to refuse, grouped by similarity,
    plus answer-rate statistics. Each group points at the material file closest to the question."""
    return {
        "stats": core.stats(course_id),
        "clusters": core.unanswered_clusters(course_id, limit=max(1, min(limit, 50))),
    }


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
