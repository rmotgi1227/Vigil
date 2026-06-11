#!/bin/bash
# Vigil autonomous runner
# Starts the alert listener in the background, then launches the CV pipeline.
# Fall detected by CV → Postgres INSERT → trigger fires → NOTIFY →
# listener catches it → Claude summary → WhatsApp + call fires automatically.

set -e
VENV=~/Vigil/.venv/bin/python
DIR="$(cd "$(dirname "$0")" && pwd)"

# Load env
set -a; source "$DIR/.env"; set +a

echo "🛡  Starting Vigil alert listener..."
"$VENV" "$DIR/vigil/alert_listener.py" &
LISTENER_PID=$!
echo "   Listener PID: $LISTENER_PID"
sleep 1

# If a CV pipeline script exists, launch it — otherwise just keep listener alive
CV_PIPELINE="$DIR/vigil/ingest.py"
if [ -f "$CV_PIPELINE" ]; then
    echo "📷  Starting CV pipeline..."
    "$VENV" "$CV_PIPELINE"
else
    echo "📷  No CV pipeline found at vigil/ingest.py"
    echo "   Listener is running — any fall written to Postgres will trigger alerts."
    echo "   Press Ctrl+C to stop."
    wait $LISTENER_PID
fi