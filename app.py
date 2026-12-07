"""Flask web UI for the course assistant.

Architecture: the UI never touches the knowledge base directly. Every lookup is an MCP tool
call to the server defined in mcp_server.py (connected in-process here, so there is no
subprocess to manage). The very same server can be started over stdio for other MCP clients,
see demo_mcp_client.py.

    python app.py            # http://127.0.0.1:5000
"""
import asyncio
import json
import os

from flask import Flask, jsonify, render_template, request
from mcp import Client

from mcp_server import mcp as mcp_server

app = Flask(__name__)

EXAMPLES = {
    "data-analytics": [
        "What happens if I submit an assignment late?",
        "Is there a written exam?",
        "Voiko tehtävän palauttaa myöhässä?",
        "Can I use R instead of Python?",
        "Will there be a guest lecture from a company?",
    ],
    "web-dev": [
        "When and where is the written exam?",
        "Which web framework does the course use?",
        "Are late submissions accepted?",
        "Will the course cover Kubernetes?",
    ],
}


def call_tool(name: str, **arguments):
    """Call one MCP tool and return its result as plain Python data."""

    async def run():
        async with Client(mcp_server) as client:
            return await client.call_tool(name, arguments)

    result = asyncio.run(run())
    if result.is_error:
        raise RuntimeError(result.content[0].text if result.content else "MCP tool error")
    data = result.structured_content
    if data is None:  # tools that return a dict come back as JSON text
        data = json.loads(result.content[0].text)
    if isinstance(data, dict) and set(data) == {"result"}:  # list results are wrapped by the SDK
        data = data["result"]
    return data


def course_by_id(course_id: str):
    return next((c for c in call_tool("list_courses") if c["id"] == course_id), None)


@app.get("/")
def index():
    courses = call_tool("list_courses")
    selected = next((c for c in courses if c["id"] == request.args.get("course")), courses[0])
    return render_template(
        "index.html", courses=courses, course=selected, examples=EXAMPLES.get(selected["id"], [])
    )


@app.post("/api/ask")
def api_ask():
    payload = request.get_json(silent=True) or {}
    course_id = str(payload.get("course", ""))
    question = str(payload.get("question", "")).strip()
    if not question:
        return jsonify(error="Please type a question."), 400
    if len(question) > 500:
        return jsonify(error="The question is too long (500 characters at most)."), 400
    if not course_by_id(course_id):
        return jsonify(error="Unknown course."), 404
    return jsonify(call_tool("ask_course_question", course_id=course_id, question=question))


@app.get("/teacher/<course_id>")
def teacher(course_id):
    course = course_by_id(course_id)
    if not course:
        return render_template("error.html", message="Unknown course."), 404
    data = call_tool("list_unanswered_questions", course_id=course_id, limit=15)
    stats = data["stats"]
    rate = round(100 * stats["answered"] / stats["total"]) if stats["total"] else None
    return render_template(
        "teacher.html", course=course, courses=call_tool("list_courses"),
        stats=stats, answer_rate=rate, clusters=data["clusters"],
    )


@app.errorhandler(RuntimeError)
def tool_failure(error):
    app.logger.error("MCP tool failed: %s", error)
    return jsonify(error="The assistant could not process that request."), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
