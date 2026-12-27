#!/bin/bash
# Alert (macOS notification) when the public forecast is too old.
# Runs on the Mac, not the VM, so it also catches the VM being off.
URL="${URL:-https://laurentpointca.github.io/riviere/forecast.json}"
MAX_HOURS="${MAX_HOURS:-24}"

alert() {
    echo "$(date '+%F %T') ALERT: $1"
    osascript -e "display notification \"$1\" with title \"Riviere forecast\" sound name \"Basso\""
}

# Retry: the network may not be up yet just after the Mac wakes.
json=$(curl -fsS -m 30 --retry 5 --retry-delay 30 --retry-all-errors "$URL?t=$(date +%s)")
ts=$(printf '%s' "$json" | sed -n 's/.*"generated_at": *"\([^"]*\)".*/\1/p')
epoch=$(date -j -u -f '%Y-%m-%dT%H:%M:%SZ' "$ts" +%s 2>/dev/null)

if [[ -z "$epoch" ]]; then
    alert "Could not read the public forecast."
    exit 1
fi

age=$(( ($(date +%s) - epoch) / 3600 ))
if (( age >= MAX_HOURS )); then
    alert "No new forecast for ${age} hours. Check the VM."
else
    echo "$(date '+%F %T') OK: forecast is ${age} hours old."
fi
