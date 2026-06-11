"""Hex Python cell — Ask Vigil (pure-stdlib agent, template).

Paste this entire file into a Python cell in Hex. Replace the placeholder
values below with real credentials BEFORE running. Do NOT commit a copy
with real secrets — keep the filled-in copy local only.

Hex setup:
  1. App Builder → drag a Text input → set Variable name to `question`
  2. Drag this cell's output card onto the same tab
  3. Type a question (e.g. "How is mom doing today?") and press Enter
     → Code 22 reruns → answer card renders below

This cell calls Anthropic + ClickHouse via urllib only — no `anthropic`
or `clickhouse_connect` package required (Hex's Python env can't install).
"""
import base64
import json
import urllib.request
from IPython.display import HTML, display

# ─── credentials (REPLACE BEFORE RUNNING) ─────────────────────────────────────
ANTHROPIC_KEY = "PASTE_ANTHROPIC_KEY"
CH_HOST = "PASTE_CH_HOST"           # e.g. xxxxxx.us-east-1.aws.clickhouse.cloud
CH_USER = "default"
CH_PASSWORD = "PASTE_CH_PASSWORD"
CH_DB = "vigil"
PERSON_ID = "eleanor"
MODEL = "claude-sonnet-4-5"

SCHEMA_DOC = """
ClickHouse tables (database vigil):
activity_daily(person_id, day Date, activity, minutes Float64)
location_hourly(person_id, hour DateTime, location, visits UInt64)
events(person_id, camera_id, ts DateTime64, activity, location, confidence, is_fall UInt8, caption, embedding Array(Float32))
alerts(person_id, ts DateTime64, kind, severity, message)

Notes:
- person_id = 'eleanor'
- Today = max(day) in activity_daily for this person.
"""

SYSTEM_PROMPT = "You are Vigil. Answer briefly, warmly. Always ground in query results.\n\nANOMALY DETECTION for any today/this week question:\n1. Pull today per-activity minutes from activity_daily.\n2. Compute 30-day baseline mean/stddev per activity (excluding today).\n3. Flag activity UNUSUAL if outside [mean-2sd, mean+2sd] OR >40% deviation.\n4. Call out every flagged activity with delta.\n5. Do not call day typical if anything flagged.\n\nSchema:\n" + SCHEMA_DOC

NL2SQL_TOOL = {
    "name": "run_clickhouse",
    "description": "Execute read-only ClickHouse SQL query, return rows.",
    "input_schema": {
        "type": "object",
        "properties": {"sql": {"type": "string"}},
        "required": ["sql"],
    },
}


def ch_query(sql):
    creds = CH_USER + ":" + CH_PASSWORD
    auth = base64.b64encode(creds.encode()).decode()
    url = "https://" + CH_HOST + ":8443/?database=" + CH_DB + "&default_format=JSON"
    headers = {"Authorization": "Basic " + auth}
    req = urllib.request.Request(url, data=sql.encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode()
    return json.loads(body).get("data", [])


def anthropic_call(messages):
    payload = {
        "model": MODEL,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "tools": [NL2SQL_TOOL],
        "messages": messages,
    }
    body = json.dumps(payload).encode()
    headers = {
        "x-api-key": ANTHROPIC_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def ask_vigil(q):
    messages = [{"role": "user", "content": q}]
    for turn in range(4):
        resp = anthropic_call(messages)
        content = resp["content"]
        messages.append({"role": "assistant", "content": content})
        tool_calls = [b for b in content if b["type"] == "tool_use"]
        if not tool_calls:
            return "".join(b["text"] for b in content if b["type"] == "text")
        results = []
        for tc in tool_calls:
            sql = tc["input"]["sql"]
            try:
                rows = ch_query(sql)
                out = json.dumps(rows[:50], default=str)
            except Exception as exc:
                out = "ERROR: " + str(exc)
            results.append({"type": "tool_result", "tool_use_id": tc["id"], "content": out})
        messages.append({"role": "user", "content": results})
    return "Sorry - I couldn't pull that up just now."


try:
    q = (question or "").strip()
except NameError:
    q = "How is mom doing today?"

if not q:
    answer_html = "<div style='color:#888'>Type a question above.</div>"
else:
    try:
        answer = ask_vigil(q)
    except Exception as e:
        answer = "WARN " + type(e).__name__ + ": " + str(e)
    safe = answer.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
    safe_q = q.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    answer_html = (
        "<div style='background:#1a1d24;border-radius:12px;padding:20px 24px;"
        "font-family:sans-serif;color:#e6e6e6;border-left:4px solid #ff5470;"
        "max-width:900px;'>"
        "<div style='font-size:11px;letter-spacing:1.5px;color:#888;"
        "text-transform:uppercase;margin-bottom:8px;'>Ask Vigil - Eleanor</div>"
        "<div style='color:#aab;font-style:italic;margin-bottom:14px;"
        "border-bottom:1px solid #2a2d36;padding-bottom:12px;'>"
        + safe_q +
        "</div>"
        "<div style='font-size:15px;line-height:1.55;'>" + safe + "</div>"
        "</div>"
    )

display(HTML(answer_html))
