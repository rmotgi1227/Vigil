#!/usr/bin/env python3
"""
vigil/alert_listener.py

Two alert sources:
  1. Postgres NOTIFY 'fall_alert'  — fires instantly on INSERT with is_fall=TRUE
  2. ClickHouse anomaly poll       — every 10s, anomaly_sigma > 2.0

For each alert:
  - Claude generates a plain-English summary
  - WhatsApp message sent via Twilio
  - Voice call placed with an escalation menu:
      Press 1  → acknowledge
      Press 2+ → forward to a contact from escalation_contacts table

Escalation contacts are stored in Postgres:
    escalation_contacts(person_id, digit, name, phone)

The TwiML callback server runs on TWIML_PORT (default 8080).
Expose it publicly with:  ngrok http 8080
Then set TWIML_BASE_URL=https://<your-ngrok-id>.ngrok.io in .env
"""

import json
import os
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import anthropic
import clickhouse_connect
import psycopg
from dotenv import load_dotenv
from twilio.rest import Client as TwilioClient

load_dotenv(Path(__file__).parent.parent / ".env")

# ── Config ────────────────────────────────────────────────────

PG_DSN = (
    f"host={os.environ['PG_HOST']} "
    f"port={os.environ['PG_PORT']} "
    f"user={os.environ['PG_USER']} "
    f"password={os.environ['PG_PASSWORD']} "
    f"dbname={os.environ['PG_DATABASE']} "
    f"sslmode={os.environ.get('PG_SSLMODE', 'require')}"
)

TWILIO_SID      = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_TOKEN    = os.environ["TWILIO_AUTH_TOKEN"]
WHATSAPP_FROM   = os.environ["WHATSAPP_FROM"]
WHATSAPP_TO     = os.environ["WHATSAPP_TO"]
CALL_FROM       = os.environ["TWILIO_FROM_NUMBER"]
CALL_TO         = os.environ["TWILIO_CALL_TO"]
ANTHROPIC_KEY   = os.environ["ANTHROPIC_API_KEY"]
CH_DATABASE     = os.environ.get("CLICKHOUSE_DATABASE", "vigil")
TWIML_BASE_URL  = os.environ.get("TWIML_BASE_URL", "").rstrip("/")
TWIML_PORT      = int(os.environ.get("TWIML_PORT", "8080"))


# ── Escalation contacts ───────────────────────────────────────

def _get_escalation_contacts(person_id: str) -> dict[str, dict]:
    """Returns {digit: {name, phone}} from Postgres."""
    with psycopg.connect(PG_DSN) as pg:
        rows = pg.execute(
            "SELECT digit, name, phone FROM escalation_contacts "
            "WHERE person_id = %s ORDER BY digit",
            (person_id,),
        ).fetchall()
    return {row[0]: {"name": row[1], "phone": row[2]} for row in rows}


# ── TwiML helpers ─────────────────────────────────────────────

def _build_initial_twiml(summary: str, person_id: str) -> str:
    contacts = _get_escalation_contacts(person_id)
    neighbor_name = contacts.get("2", {}).get("name", "a neighbor")

    action_url = f"{TWIML_BASE_URL}/twiml/escalate?person_id={urllib.parse.quote(person_id)}"

    return (
        "<Response>"
        "<Say voice='Polly.Joanna'>"
        "This is an urgent alert from Vigil, your AI care guardian. "
        f"{summary} "
        "Would you like to handle this yourself, or get additional help? "
        "Press 1 if you are acknowledging the situation and heading over now. "
        f"Press 2 to forward this alert and connect to {neighbor_name}. "
        "Press 3 to notify emergency services. "
        "Please make your selection now."
        "</Say>"
        f"<Gather numDigits='1' timeout='15' action='{action_url}'>"
        "</Gather>"
        "<Say voice='Polly.Joanna'>We did not receive a response. Please check on your loved one immediately.</Say>"
        "</Response>"
    )


def _build_escalate_twiml(digit: str, person_id: str) -> str:
    if digit == "1":
        return (
            "<Response>"
            "<Say voice='Polly.Joanna'>"
            "Got it. You have acknowledged the situation. "
            "Please get to your loved one as quickly as possible. "
            "Vigil will continue monitoring. Stay safe."
            "</Say>"
            "</Response>"
        )

    # Digit 3 is always the "emergency services" demo option.
    # It NEVER dials any number — it only plays a confirmation message.
    if digit == "3":
        return (
            "<Response>"
            "<Say voice='Polly.Joanna'>"
            "Emergency services have been notified and are on their way. "
            "Please stay on the line or proceed to the location immediately."
            "</Say>"
            "</Response>"
        )

    contacts = _get_escalation_contacts(person_id)
    contact = contacts.get(digit)
    if contact:
        return (
            "<Response>"
            f"<Say voice='Polly.Joanna'>Connecting you to {contact['name']}.</Say>"
            f"<Dial><Number>{contact['phone']}</Number></Dial>"
            "</Response>"
        )
    return (
        "<Response>"
        "<Say voice='Polly.Joanna'>Sorry, that option is not available. Goodbye.</Say>"
        "</Response>"
    )


# ── Embedded TwiML HTTP server ────────────────────────────────

class TwiMLHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # silence access logs

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode()
        params = urllib.parse.parse_qs(body)
        digit = (params.get("Digits") or [""])[0]

        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        person_id = (qs.get("person_id") or ["eleanor"])[0]

        if parsed.path == "/twiml/escalate":
            twiml = _build_escalate_twiml(digit, person_id)
        else:
            twiml = "<Response><Say>Invalid path.</Say></Response>"

        self.send_response(200)
        self.send_header("Content-Type", "text/xml")
        self.end_headers()
        self.wfile.write(twiml.encode())


def _start_twiml_server():
    server = HTTPServer(("0.0.0.0", TWIML_PORT), TwiMLHandler)
    print(f"🌐 TwiML server on :{TWIML_PORT}  (set TWIML_BASE_URL to your ngrok URL)")
    server.serve_forever()


# ── Helpers ───────────────────────────────────────────────────

def _log_alert(person_id: str, alert_type: str, message: str, ts):
    with psycopg.connect(PG_DSN) as pg:
        pg.execute(
            "INSERT INTO alert_log (person_id, alert_type, message, ts) "
            "VALUES (%s, %s, %s, %s)",
            (person_id, alert_type, message, ts),
        )


def _claude_summary(alert_type: str, payload: dict) -> str:
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)
    resp = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=150,
        messages=[{
            "role": "user",
            "content": (
                f"Write a 2-3 sentence plain English alert for a family member. "
                f"Alert type: {alert_type}. "
                f"Person: {payload.get('person_id', 'unknown')}. "
                f"Location: {payload.get('location', 'unknown')}. "
                f"Time: {payload.get('ts', 'unknown')}. "
                f"Confidence/severity: {payload.get('confidence', '')}. "
                f"Be calm, clear, and factual. No markdown."
            ),
        }],
    )
    return resp.content[0].text.strip()


def _send_whatsapp(body: str):
    client = TwilioClient(TWILIO_SID, TWILIO_TOKEN)
    msg = client.messages.create(body=body, from_=WHATSAPP_FROM, to=WHATSAPP_TO)
    print(f"   💬 WhatsApp sent → {WHATSAPP_TO}  (sid={msg.sid})")


def _make_call(summary: str, person_id: str):
    if TWIML_BASE_URL:
        twiml = _build_initial_twiml(summary, person_id)
    else:
        # No public URL — simple acknowledgement call, no escalation menu
        twiml = (
            "<Response>"
            "<Say voice='Polly.Joanna'>"
            "This is an urgent alert from Vigil. "
            f"{summary} "
            "Press any key to acknowledge."
            "</Say>"
            "<Gather numDigits='1' timeout='10'/>"
            "<Say voice='Polly.Joanna'>Alert acknowledged. Thank you.</Say>"
            "</Response>"
        )
    client = TwilioClient(TWILIO_SID, TWILIO_TOKEN)
    call = client.calls.create(twiml=twiml, from_=CALL_FROM, to=CALL_TO)
    print(f"   📞 Call initiated → {CALL_TO}  (sid={call.sid})")


# ── Alert handler (runs in background thread) ─────────────────

def handle_alert(alert_type: str, payload: dict):
    person_id = payload.get("person_id", "unknown")
    ts        = payload.get("ts") or datetime.now(timezone.utc)

    print(f"\n🚨 {alert_type.upper()} | {person_id} @ {payload.get('location')} [{ts}]")

    try:
        summary = _claude_summary(alert_type, payload)
        print(f"   Claude: {summary}")
        _log_alert(person_id, alert_type, summary, ts)
        _send_whatsapp(summary)
        _make_call(summary, person_id)
    except Exception as e:
        print(f"   ❌ Alert handling failed: {e}")


def _dispatch(alert_type: str, payload: dict):
    threading.Thread(
        target=handle_alert,
        args=(alert_type, payload),
        daemon=True,
    ).start()


# ── ClickHouse anomaly poller (background thread) ─────────────

_seen_anomalies: set[str] = set()

def poll_anomalies():
    ch = clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", 8443)),
        username=os.environ["CLICKHOUSE_USER"],
        password=os.environ["CLICKHOUSE_PASSWORD"],
        database=CH_DATABASE,
        secure=os.environ.get("CLICKHOUSE_SECURE", "true").lower() == "true",
    )
    print("⏱  ClickHouse anomaly poller started (every 10s)")
    while True:
        try:
            rows = ch.query("""
                SELECT person_id, activity, day, anomaly_sigma
                FROM baseline_anomaly_v
                WHERE day = (SELECT max(day) FROM activity_daily)
                  AND anomaly_sigma > 2.0
                ORDER BY anomaly_sigma DESC
                LIMIT 10
            """).named_results()

            for row in rows:
                key = f"{row['person_id']}:{row['activity']}:{row['day']}"
                if key not in _seen_anomalies:
                    _seen_anomalies.add(key)
                    _dispatch("anomaly", {
                        "person_id":  row["person_id"],
                        "location":   row["activity"],
                        "ts":         str(row["day"]),
                        "confidence": round(float(row["anomaly_sigma"]), 2),
                    })
        except Exception as e:
            print(f"   ⚠️  ClickHouse poll error: {e}")

        time.sleep(10)


# ── Postgres NOTIFY listener (main thread, blocking) ──────────

def listen_falls():
    with psycopg.connect(PG_DSN, autocommit=True) as pg:
        pg.execute("LISTEN fall_alert")
        print("👂 Listening on Postgres 'fall_alert'...")
        for notify in pg.notifies():
            payload = json.loads(notify.payload)
            _dispatch("fall", payload)


# ── Entrypoint ────────────────────────────────────────────────

if __name__ == "__main__":
    print("🛡  Vigil alert listener starting...")

    threading.Thread(target=_start_twiml_server, daemon=True).start()
    threading.Thread(target=poll_anomalies, daemon=True).start()

    listen_falls()  # blocks — Postgres NOTIFY loop runs on main thread
