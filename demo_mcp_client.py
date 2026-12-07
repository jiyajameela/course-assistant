"""Talk to the course-assistant MCP server over stdio, the way Claude Desktop or any other
MCP client would. It starts mcp_server.py as a subprocess, lists its tools and calls two of them.

    python demo_mcp_client.py
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = Path(__file__).resolve().parent / "mcp_server.py"


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with Client(params) as client:
        tools = await client.list_tools()
        print("Tools offered by the server:")
        for tool in tools.tools:
            print(f"  - {tool.name}: {(tool.description or '').splitlines()[0]}")

        for question in ("What happens if I submit an assignment late?",
                         "Will there be a guest lecture from a company?"):
            result = await client.call_tool(
                "ask_course_question", {"course_id": "data-analytics", "question": question})
            answer = json.loads(result.content[0].text)
            print(f"\nQ: {question}")
            print(f"A: {answer['answer'] or 'REFUSED (' + answer['reason'] + ')'}")


if __name__ == "__main__":
    asyncio.run(main())
