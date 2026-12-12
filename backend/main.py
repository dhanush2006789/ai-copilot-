import json
import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"

app = FastAPI()

class ChatRequest(BaseModel):
    messages: list[dict]

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/chat")
async def chat(req: ChatRequest):
    async def stream():
        payload = {"model": MODEL, "messages": req.messages, "stream": True}
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", OLLAMA_URL, json=payload) as r:
                async for line in r.aiter_lines():
                    if line:
                        data = json.loads(line)
                        yield data.get("message", {}).get("content", "")
    return StreamingResponse(stream(), media_type="text/plain")