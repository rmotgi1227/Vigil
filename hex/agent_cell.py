"""Hex Python cell — Ask Vigil (self-contained agent).

Paste this entire file into a Python cell in Hex. It calls Anthropic + ClickHouse
directly (no `vigil` import — Hex's Python env doesn't have the package).

Hex setup (one-time):
  1. App Builder → drag a "Text input" component → set its Variable name to
     `question` (default value: "How is mom doing today?")
  2. Drag a "Button" component → label "Ask Vigil" → set its Variable name
     to `ask_clicked` (boolean)
  3. Settings → Secrets → add:
       ANTHROPIC_API_KEY        = sk-ant-...
       CLICKHOUSE_HOST          = a0ge1zbdj0.us-east-1.aws.clickhouse.cloud
       CLICKHOUSE_USER          = default
       CLICKHOUSE_PASSWORD      = <your CH cloud password>
       CLICKHOUSE_DATABASE      = vigil
  4. This cell runs whenever `ask_clicked` flips → answer renders below.

The cell's output is a styled HTML answer card.
"""
import json
import os

import anthropic
import clickhouse_connect
from IPython.display import HTML, display

PERSON_ID = "eleanor"
MODEL = "claude-sonnet-4-5"

SCHEMA_DOC = f"""
ClickHouse tables (database `vigil`):

activity_daily(person_id, day Date, activity, minutes Float64)
  PRIMARY source for "what did X do today / this week / lately", totals, averages,
  anomalies. activity in {{walking, sitting, in_bed, eating, bathroom}}.

location_hourly(person_id, hour DateTime, location, visits UInt64)

events(person_id, camera_id, ts DateTime64, activity, location, confidence,
       is_fall UInt8, caption, embedding Array(Float32))
  Raw per-event log. Use ONLY for fall lookups or caption/semantic search —
  never for activity totals.

alerts(person_id, ts DateTime64, kind, severity, message)
  Use for "any alerts today?" — kind in {{fall, anomaly, distress}}.

Notes:
- Current person_id is '{PERSON_ID}'.
- "Today" = the latest `day` present in activity_daily for this person.
  Resolve with: day = (SELECT max(day) FROM activity_daily WHERE person_id='{PERSON_ID}')
- Keep queries small; this powers a live demo.
"""

SYSTEM_PROMPT = f"""You are Vigil, a calm, caring assistant helping family check on an elderly relative. Answer briefly and warmly. Always ground answers in query results.

ANOMALY DETECTION — REQUIRED for any 'today' / 'this week' / activity-summary question:
1. Pull today's per-activity minutes from activity_daily.
2. Compute the 30-day baseline mean and stddev per activity (excluding today).
3. Flag an activity as UNUSUAL if today's value is outside [mean - 2*sd, mean + 2*sd], OR if it deviates from the mean by more than 40% (whichever triggers first).
4. In the reply, explicitly call out every flagged activity with the delta (e.g. 'Bathroom: 100 min — 2.5x her usual 40 min, worth checking on'). Do NOT call a day 'balanced' or 'typical' if any activity is flagged.
5. If nothing is flagged, then it is fine to describe the day as typical.

Schema:
{SCHEMA_DOC}
"""

NL2SQL_TOOL = {
    "name": "run_clickhouse",
    "description": "Execute a single read-only ClickHouse SQL query and return rows.",
    "input_schema": {
        "type": "object",
        "properties": {"sql": {"type": "string", "description": "the SELECT query"}},
        "required": ["sql"],
    },
}


def _ch():
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=8443,
        username=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ.get("CLICKHOUSE_DATABASE", "vigil"),
        secure=True,
    )


def ask_vigil(q: str) -> str:
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    ch = _ch()
    messages = [{"role": "user", "content": q}]
    for _ in range(4):
        resp = client.messages.create(
            model=MODEL, max_tokens=1024, system=SYSTEM_PROMPT,
            tools=[NL2SQL_TOOL], messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})
        tool_calls = [b for b in resp.content if b.type == "tool_use"]
        if not tool_calls:
            return "".join(b.text for b in resp.content if b.type == "text")
        results = []
        for tc in tool_calls:
            try:
                rows = ch.query(tc.input["sql"]).result_rows
                out = json.dumps(rows[:50], default=str)
            except Exception as exc:
                out = f"ERROR: {exc}"
            results.append({"type": "tool_result", "tool_use_id": tc.id, "content": out})
        messages.append({"role": "user", "content": results})
    return "Sorry — I couldn't pull that up just now."


# ── Render ────────────────────────────────────────────────────────────────────
# Hex re-runs the cell when bound input variables change. We render whether or
# not the button has been clicked, so judges see something on load.
try:
    q = (question or "").strip()                          # noqa: F821
except NameError:
    q = "How is mom doing today?"

if not q:
    answer_html = "<div style='color:#888'>Type a question above and click <b>Ask Vigil</b>.</div>"
else:
    try:
        answer = ask_vigil(q)
    except Exception as e:
        answer = f"⚠️ {e}"
    # Escape & preserve newlines
    safe = (answer.replace("&", "&amp;").replace("<", "&lt;")
                  .replace(">", "&gt;").replace("\n", "<br>"))
    safe_q = (q.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    answer_html = f"""
    <div style="background:#1a1d24;border-radius:12px;padding:20px 24px;
                font-family:-apple-system,sans-serif;color:#e6e6e6;
                border-left:4px solid #ff5470;max-width:900px;">
      <div style="font-size:11px;letter-spacing:1.5px;color:#888;
                  text-transform:uppercase;margin-bottom:8px;">
        Ask Vigil — Eleanor
      </div>
      <div style="color:#aab;font-style:italic;margin-bottom:14px;
                  border-bottom:1px solid #2a2d36;padding-bottom:12px;">
        “{safe_q}”
      </div>
      <div style="font-size:15px;line-height:1.55;">{safe}</div>
    </div>
    """

display(HTML(answer_html))
