import ast
import asyncio
import json
import operator
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are a helpful assistant. Use the calculator tool for any math "
        "and the web_search tool for current or unknown information. "
        "For simple conversation, answer directly without tools."
    ),
}

app = FastAPI()


class ChatRequest(BaseModel):
    messages: list[dict]


# ---------- TOOLS ----------
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    try:
        return str(_eval(ast.parse(str(expression), mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


def web_search(query: str) -> str:
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        results = DDGS().text(str(query), max_results=3)
        return "\n".join(f"{r['title']}: {r['body']}" for r in results) or "No results"
    except Exception as e:
        return f"Search error: {e}"


TOOL_FUNCTIONS = {"calculator": calculator, "web_search": web_search}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression like 12*(3+4)",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


async def run_tool(name: str, args) -> str:
    func = TOOL_FUNCTIONS.get(name)
    if not func:
        return f"Unknown tool: {name}"
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return "Error: tool arguments were not valid"
    if not isinstance(args, dict):
        return "Error: tool arguments were not valid"
    try:
        # run in a thread so slow tools (web search) don't freeze the server
        return str(await asyncio.to_thread(func, **args))
    except TypeError as e:
        return f"Error: wrong arguments ({e})"


# ---------- ROUTES ----------
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/chat")
async def chat(req: ChatRequest):
    async def stream():
        messages = [SYSTEM_PROMPT] + list(req.messages)
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                for _ in range(5):  # max 5 tool rounds
                    r = await client.post(
                        OLLAMA_URL,
                        json={
                            "model": MODEL,
                            "messages": messages,
                            "tools": TOOLS,
                            "stream": False,
                        },
                    )
                    data = r.json()
                    if "message" not in data:
                        yield f"Ollama error: {data.get('error', data)}"
                        return

                    msg = data["message"]
                    calls = msg.get("tool_calls")
                    if not calls:
                        yield msg.get("content", "")
                        return

                    messages.append(msg)
                    for call in calls:
                        name = call["function"]["name"]
                        args = call["function"].get("arguments", {})
                        yield f"\n[🔧 using {name}: {args}]\n"
                        result = await run_tool(name, args)
                        messages.append(
                            {"role": "tool", "tool_name": name, "content": result}
                        )
                yield "\n(Stopped: too many tool steps)"
        except httpx.ConnectError:
            yield "Cannot reach Ollama. Open the Ollama app and try again."

    return StreamingResponse(stream(), media_type="text/plain")