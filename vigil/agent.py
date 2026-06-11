"""The agent: natural language → ClickHouse → plain-English answer.

A worried daughter asks "did mom eat breakfast?" — Claude turns that into a
ClickHouse query against the schema, runs it, and narrates the result.

Two modes:
  - text query  : "how did she sleep this week?"  → SQL → answer
  - semantic    : "show me when she seemed confused" → CLIP text embed → vector search
"""
from __future__ import annotations
import json

import anthropic

from .config import settings
from .db import ch_client

MODEL = "claude-sonnet-4-5"

SCHEMA_DOC = """
ClickHouse tables (database `vigil`):

activity_daily(person_id, day Date, activity, minutes Float64)
  PRIMARY source for "what did X do today/this week", totals, averages, anomalies.
  activity in {walking, sitting, in_bed, eating, bathroom}

location_hourly(person_id, hour DateTime, location, visits UInt64)

events(person_id, camera_id, ts DateTime64, activity, location, confidence,
       is_fall UInt8, caption, embedding Array(Float32))
  Raw per-event log. May be empty in demo. Use ONLY for fall lookups or
  semantic/caption search — never for activity totals.

Notes:
- Current person_id is '%s'.
- Default to activity_daily for activity questions.
- "Today" = the latest `day` present in the table for this person
  (resident's local date may lag CH's UTC today()). Resolve with
  `day = (SELECT max(day) FROM activity_daily WHERE person_id = '%s')`
  rather than `day = today()`.
- Keep queries small; this powers a live demo.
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


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=settings.anthropic_key)


def ask(question: str, person_id: str | None = None) -> str:
    """Answer a natural-language question about the resident, grounded in ClickHouse."""
    person_id = person_id or settings.person_id
    client = _client()
    ch = ch_client()
    system = (
        "You are Vigil, a calm, caring assistant helping family check on an elderly "
        "relative. Answer briefly and warmly. Always ground answers in query results.\n"
        "\n"
        "ANOMALY DETECTION — REQUIRED for any 'today' / 'this week' / activity-summary "
        "question:\n"
        "1. Pull today's per-activity minutes from activity_daily.\n"
        "2. In the SAME or a follow-up query, compute the 30-day baseline mean and "
        "   stddev per activity (exclude today). Example:\n"
        "     SELECT activity, avg(minutes) AS mean, stddevPop(minutes) AS sd\n"
        "     FROM activity_daily\n"
        "     WHERE person_id = '%s' AND day < (SELECT max(day) FROM activity_daily "
        "WHERE person_id = '%s')\n"
        "     AND day >= (SELECT max(day) FROM activity_daily WHERE person_id = '%s') - 30\n"
        "     GROUP BY activity\n"
        "3. For each activity, flag it as UNUSUAL if today's value is outside "
        "   [mean - 2*sd, mean + 2*sd], OR if it deviates from the mean by more than "
        "   40%% (use whichever triggers first — protects against tiny stddev).\n"
        "4. In the reply, explicitly call out every flagged activity with the delta "
        "   (e.g. 'Bathroom: 100 min — 2.5x her usual 40 min, worth checking on'). "
        "   Do NOT call a day 'balanced' or 'typical' if any activity is flagged.\n"
        "5. If nothing is flagged, then it is fine to describe the day as typical.\n"
        "\n"
        "Schema:\n" + (SCHEMA_DOC % (person_id, person_id))
    ) % (person_id, person_id, person_id)

    messages = [{"role": "user", "content": question}]
    for _ in range(4):   # allow a couple of query round-trips
        resp = client.messages.create(
            model=MODEL, max_tokens=1024, system=system,
            tools=[NL2SQL_TOOL], messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})

        tool_calls = [b for b in resp.content if b.type == "tool_use"]
        if not tool_calls:
            return "".join(b.text for b in resp.content if b.type == "text")

        results = []
        for tc in tool_calls:
            sql = tc.input["sql"]
            try:
                rows = ch.query(sql).result_rows
                out = json.dumps(rows[:50], default=str)
            except Exception as exc:                       # let Claude self-correct
                out = f"ERROR: {exc}"
            results.append({"type": "tool_result", "tool_use_id": tc.id, "content": out})
        messages.append({"role": "user", "content": results})
    return "Sorry — I couldn't pull that up just now."


def semantic_search(text: str, person_id: str | None = None, k: int = 5) -> list[dict]:
    """Find moments matching a description via CLIP text→image vector search."""
    import open_clip, torch
    from .cv import _get_clip
    person_id = person_id or settings.person_id
    model, _ = _get_clip()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        q = model.encode_text(tokenizer([text]))
        q = (q / q.norm(dim=-1, keepdim=True))[0].tolist()

    sql = """
        SELECT ts, activity, location, caption,
               cosineDistance(embedding, {q:Array(Float32)}) AS dist
        FROM events WHERE person_id = {p:String}
        ORDER BY dist ASC LIMIT {k:UInt8}
    """
    rows = ch_client().query(
        sql, parameters={"q": q, "p": person_id, "k": k}
    ).result_rows
    return [{"ts": str(r[0]), "activity": r[1], "location": r[2],
             "caption": r[3], "distance": r[4]} for r in rows]


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Did mom eat breakfast today and how is she doing?"
    print(ask(q))
