import json
import re
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_FILE = DATA_DIR / "logs.json"
EVAL_FILE = DATA_DIR / "eval_runs.json"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


LOGS: list[dict] = _load(LOG_FILE)
EVAL_RUNS: list[dict] = _load(EVAL_FILE)

router = APIRouter()

# Fixed test questions. "tool" = tool that must be used (None = no tool allowed).
# "contains" = text that must appear in the final answer (None = no check).
TESTS = [
    {
        "question": "Use the calculator to compute 4837 * 129 + 77",
        "tool": "calculator",
        "contains": "624050",
    },
    {
        "question": "What is 15% of 240? Use the calculator.",
        "tool": "calculator",
        "contains": "36",
    },
    {"question": "Say hello", "tool": None, "contains": "hello"},
    {
        "question": "Search the web for the latest AI news",
        "tool": "web_search",
        "contains": None,
    },
]


def extract_tools(text: str) -> list[str]:
    return re.findall(r"\[(?:🔧 using|⏳ approval needed:) (\w+)", text)


def classify(reply: str) -> str:
    if "Ollama error" in reply or "Cannot reach Ollama" in reply:
        return "error"
    if "Stopped: too many tool steps" in reply:
        return "too_many_steps"
    if not reply.strip():
        return "empty"
    return "ok"


def check_test(test: dict, reply: str, tools: list[str]):
    tool_ok = (test["tool"] in tools) if test["tool"] else (not tools)
    clean = re.sub(r"\[(?:🔧|⏳|✅|❌|📋)[^\n]*\n?", "", reply)
    clean = clean.replace(",", "").lower()
    contains_ok = test["contains"] is None or test["contains"].lower() in clean
    return tool_ok, contains_ok


def log_request(question: str, plan: bool, reply: str, seconds: float):
    LOGS.append(
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": question[:200],
            "plan": plan,
            "tools": extract_tools(reply),
            "approved": reply.count("[✅ approved]"),
            "denied": reply.count("[❌ denied]"),
            "seconds": round(seconds, 1),
            "chars": len(reply),
            "status": classify(reply),
        }
    )
    del LOGS[:-500]  # keep the last 500
    LOG_FILE.write_text(json.dumps(LOGS, ensure_ascii=False), encoding="utf-8")


def save_eval_run(passed: int, total: int):
    EVAL_RUNS.append(
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "passed": passed,
            "total": total,
        }
    )
    del EVAL_RUNS[:-50]
    EVAL_FILE.write_text(json.dumps(EVAL_RUNS), encoding="utf-8")


@router.get("/stats")
def stats():
    total = len(LOGS)
    ok = sum(1 for log in LOGS if log["status"] == "ok")
    secs = [log["seconds"] for log in LOGS]
    tool_counts: dict[str, int] = {}
    for log in LOGS:
        for t in log["tools"]:
            tool_counts[t] = tool_counts.get(t, 0) + 1
    return {
        "total": total,
        "ok": ok,
        "success_rate": round(100 * ok / total) if total else 0,
        "avg_seconds": round(sum(secs) / total, 1) if total else 0,
        "max_seconds": max(secs) if secs else 0,
        "approved": sum(log["approved"] for log in LOGS),
        "denied": sum(log["denied"] for log in LOGS),
        "tool_counts": tool_counts,
        "recent": LOGS[-20:][::-1],
        "eval_runs": EVAL_RUNS[-10:][::-1],
    }


@router.post("/logs/clear")
def clear_logs():
    LOGS.clear()
    LOG_FILE.write_text("[]", encoding="utf-8")
    return {"ok": True}


DASHBOARD_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Copilot Dashboard</title>
  <style>
    body { font-family: sans-serif; max-width: 900px; margin: 30px auto; }
    .cards { display: flex; gap: 10px; flex-wrap: wrap; }
    .card { background: #f4f4f4; padding: 12px 18px; border-radius: 6px; min-width: 120px; }
    .card .n { font-size: 26px; font-weight: bold; }
    table { border-collapse: collapse; width: 100%; margin: 8px 0 20px; font-size: 14px; }
    th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; }
    th { background: #eee; }
    .ok { color: #137333; font-weight: bold; }
    .bad { color: #b3261e; font-weight: bold; }
    button { padding: 8px 14px; margin-right: 8px; }
  </style>
</head>
<body>
  <h2>Copilot Dashboard</h2>
  <a href="/">&larr; Back to chat</a>
  <br><br>
  <div class="cards">
    <div class="card"><div class="n" id="total">0</div>Requests</div>
    <div class="card"><div class="n" id="rate">0%</div>Success rate</div>
    <div class="card"><div class="n" id="avg">0s</div>Avg time</div>
    <div class="card"><div class="n" id="max">0s</div>Slowest</div>
    <div class="card"><div class="n" id="appr">0 / 0</div>Approved / Denied</div>
  </div>

  <h3>Test suite</h3>
  <button onclick="runTests()">Run test suite</button>
  <button onclick="clearLogs()">Clear logs</button>
  <span id="teststatus"></span>
  <table id="testresults"></table>

  <h3>Test history (newest first)</h3>
  <table id="evalruns"></table>

  <h3>Tool usage</h3>
  <table id="tools"></table>

  <h3>Recent requests</h3>
  <table id="recent"></table>

  <script>
    function fill(id, header, rows) {
      const t = document.getElementById(id);
      t.innerHTML = "";
      const hr = t.insertRow();
      header.forEach(h => { const th = document.createElement("th"); th.textContent = h; hr.appendChild(th); });
      rows.forEach(cells => {
        const tr = t.insertRow();
        cells.forEach(c => {
          const td = tr.insertCell();
          if (c && typeof c === "object") { td.textContent = c.text; td.className = c.cls; }
          else td.textContent = c;
        });
      });
    }

    async function load() {
      const s = await (await fetch("/stats")).json();
      document.getElementById("total").textContent = s.total;
      document.getElementById("rate").textContent = s.success_rate + "%";
      document.getElementById("avg").textContent = s.avg_seconds + "s";
      document.getElementById("max").textContent = s.max_seconds + "s";
      document.getElementById("appr").textContent = s.approved + " / " + s.denied;
      fill("tools", ["Tool", "Times used"], Object.entries(s.tool_counts));
      fill("evalruns", ["When", "Passed", "Score"],
        s.eval_runs.map(r => [r.time, r.passed + " / " + r.total, Math.round(100 * r.passed / r.total) + "%"]));
      fill("recent", ["Time", "Question", "Plan", "Tools", "Seconds", "Status"],
        s.recent.map(r => [r.time, r.question, r.plan ? "yes" : "no", r.tools.join(", ") || "-", r.seconds,
          { text: r.status, cls: r.status === "ok" ? "ok" : "bad" }]));
    }

    async function runTests() {
      const st = document.getElementById("teststatus");
      st.textContent = " Running... this can take a minute or two";
      try {
        const res = await (await fetch("/evals/run", { method: "POST" })).json();
        st.textContent = " Passed " + res.passed + " of " + res.total;
        fill("testresults", ["Question", "Right tool?", "Right answer?", "Seconds", "Result"],
          res.results.map(r => [r.question, r.tool_ok ? "yes" : "no", r.contains_ok ? "yes" : "no", r.seconds,
            { text: r.passed ? "PASS" : "FAIL", cls: r.passed ? "ok" : "bad" }]));
      } catch (e) {
        st.textContent = " Failed: " + e;
      }
      load();
    }

    async function clearLogs() {
      await fetch("/logs/clear", { method: "POST" });
      load();
    }

    load();
  </script>
</body>
</html>
"""


@router.get("/dashboard")
def dashboard():
    return HTMLResponse(DASHBOARD_HTML)