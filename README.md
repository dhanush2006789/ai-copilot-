# AI Research & Ops Copilot

A local AI agent that chats, searches the web, answers questions from your documents with citations, remembers facts about you, asks for approval before risky actions, and defends itself against prompt injection. It runs on your own PC with a free local model, so no API key is needed.

Built in 7 days as a pair-programming project with Claude.

## Features

| Feature | What it does |
|---|---|
| Streaming chat | FastAPI backend streams replies from a local Ollama model |
| Tool calling | Calculator and web search, chosen by the model |
| RAG | Upload PDF, TXT, or MD files and get answers with filename and page citations |
| Memory | Remembers facts about you across restarts |
| Human approval | Saving a note shows Approve / Deny buttons |
| Planner mode | Splits a goal into steps, runs each, then summarizes |
| Evaluation dashboard | Logs every request and runs an automatic test suite |
| Guardrails | Prompt-injection defense, intent checks, output filtering |

## Architecture

```mermaid
flowchart LR
    U[Browser chat UI] --> API[FastAPI server]
    API --> G[Guardrails]
    G --> A[Agent loop]
    A <--> O[Ollama: llama3.2 + nomic-embed-text]
    A --> T1[Calculator]
    A --> T2[Web search]
    A --> T3[Document search / RAG]
    A --> T4[Memory]
    A --> T5[Write note - needs approval]
    T3 --> V[(JSON vector index)]
    API --> L[(Request logs)]
    L --> D[Dashboard + test suite]
```

## Security design

Small local models are easy to trick, so the important rules are enforced in code, not only in prompts:

1. Document and web results are fenced as untrusted data, and attack sentences are removed.
2. If an attack is found, risky tools (save note, remember) are blocked for the rest of the request.
3. Risky tools only run if the user's own message asked for them.
4. File writes always need a human click on Approve.
5. Replies are filtered for leaked secrets, external image links, and echoes of removed attack text.
6. The test suite includes automatic guard tests.

## Run it on your PC

Requirements: Python 3.11+, [Ollama](https://ollama.com)

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text

cd backend
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000. The dashboard is at `/dashboard`.

## Run it with Docker

Ollama stays on your PC. The app runs in a container.

```bash
docker compose up --build
```

## Testing

Open `/dashboard` and click **Run test suite**. It runs model tests (right tool, right answer) and instant guard tests (attack removal, tool gating, output filtering).

## Known limitations

- A 3B model sometimes skips tools or misreads documents. The code adds fixes (direct calculator answers, no tools for small talk), and a stronger model would improve results.
- Pattern-based injection filters cannot catch every attack. The code-level blocks and the approval step are the real protection.
- The vector index is a JSON file, which is fine for small projects. A real vector database (Qdrant, pgvector) is the next step.
- Scanned PDFs need OCR, which is not supported yet.

## Roadmap

- Swap in a stronger model (Claude API) behind the same agent loop
- Real vector database
- Model-based injection classifier
- MCP tool servers (GitHub, Drive)

## Author

PDS Karthikeya (GitHub: dhanush2006789)