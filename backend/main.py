import ast
import asyncio
import io
import json
import math
import operator
from pathlib import Path

import httpx
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from pypdf import PdfReader

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
INDEX_FILE = DATA_DIR / "index.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
EMBED_URL = "http://localhost:11434/api/embed"
MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

app = FastAPI()

# All document chunks live here: {"source", "page", "text", "embedding"}
CHUNKS: list[dict] = (
    json.loads(INDEX_FILE.read_text(encoding="utf-8")) if INDEX_FILE.exists() else []
)


def save_index():
    INDEX_FILE.write_text(json.dumps(CHUNKS), encoding="utf-8")


class ChatRequest(BaseModel):
    messages: list[dict]


def build_system_prompt() -> dict:
    files = sorted({c["source"] for c in CHUNKS})
    text = (
        "You are a helpful assistant. Use the calculator tool for math and "
        "the web_search tool for current information. For simple conversation, "
        "answer directly without tools. "
    )
    if files:
        text += (
            f"The user has uploaded these documents: {', '.join(files)}. "
            "When the question could be about their content, call "
            "search_documents first, then answer ONLY from the results and "
            "cite sources like (filename, p.3). If the results do not contain "
            "the answer, say you could not find it in the documents."
        )
    return {"role": "system", "content": text}


# ---------- EMBEDDINGS + SEARCH ----------
async def embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    async with httpx.AsyncClient(timeout=None) as client:
        for i in range(0, len(texts), 16):  # batches of 16
            r = await client.post(
                EMBED_URL, json={"model": EMBED_MODEL, "input": texts[i : i + 16]}
            )
            data = r.json()
            if "embeddings" not in data:
                raise RuntimeError(data.get("error", str(data)))
            vectors.extend(data["embeddings"])
    return vectors


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


async def search_documents(query: str) -> str:
    if not CHUNKS:
        return "No documents have been uploaded yet."
    try:
        qvec = (await embed([str(query)]))[0]
    except Exception as e:
        return f"Search error: {e}"
    ranked = sorted(CHUNKS, key=lambda c: cosine(qvec, c["embedding"]), reverse=True)
    return "\n\n".join(
        f"[{c['source']}, p.{c['page']}] {c['text']}" for c in ranked[:4]
    )


# ---------- OTHER TOOLS ----------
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


SYNC_TOOLS = {"calculator": calculator, "web_search": web_search}
ASYNC_TOOLS = {"search_documents": search_documents}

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
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the user's uploaded documents for relevant passages",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


async def run_tool(name: str, args) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return "Error: tool arguments were not valid"
    if not isinstance(args, dict):
        return "Error: tool arguments were not valid"
    try:
        if name in ASYNC_TOOLS:
            return str(await ASYNC_TOOLS[name](**args))
        if name in SYNC_TOOLS:
            return str(await asyncio.to_thread(SYNC_TOOLS[name], **args))
    except TypeError as e:
        return f"Error: wrong arguments ({e})"
    return f"Unknown tool: {name}"


# ---------- ROUTES ----------
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/documents")
def list_documents():
    names = sorted({c["source"] for c in CHUNKS})
    return {"documents": names}


@app.post("/documents/clear")
def clear_documents():
    CHUNKS.clear()
    save_index()
    return {"documents": []}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = file.filename or "file"
    raw = await file.read()
    pages: list[tuple[int, str]] = []

    try:
        if name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw))
            for i, page in enumerate(reader.pages, 1):
                pages.append((i, page.extract_text() or ""))
        elif name.lower().endswith((".txt", ".md")):
            pages.append((1, raw.decode("utf-8", errors="ignore")))
        else:
            return JSONResponse({"error": "Only .pdf, .txt and .md files"}, 400)
    except Exception as e:
        return JSONResponse({"error": f"Could not read file: {e}"}, 400)

    pieces = [(pg, c) for pg, text in pages for c in chunk_text(text)]
    if not pieces:
        return JSONResponse(
            {"error": "No text found (scanned PDFs need OCR, not supported yet)"}, 400
        )

    try:
        vectors = await embed([c for _, c in pieces])
    except httpx.ConnectError:
        return JSONResponse({"error": "Cannot reach Ollama. Open the app."}, 500)
    except Exception as e:
        return JSONResponse(
            {"error": f"Embedding failed: {e}. Did you run: ollama pull {EMBED_MODEL}"},
            500,
        )

    # replace old chunks if the same file is uploaded again
    CHUNKS[:] = [c for c in CHUNKS if c["source"] != name]
    for (pg, text), vec in zip(pieces, vectors):
        CHUNKS.append({"source": name, "page": pg, "text": text, "embedding": vec})
    save_index()
    return {"filename": name, "chunks": len(pieces)}


@app.post("/chat")
async def chat(req: ChatRequest):
    async def stream():
        messages = [build_system_prompt()] + list(req.messages)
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