#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
action="${1:-qa}"
if (( $# )); then shift; fi
case "$action" in
  qa) script=scripts/deltas_stream.py ;;
  capacity) script=scripts/deltas_capacity.py ;;
  event-qa) script=scripts/event_stream.py; set -- qa "$@" ;;
  event-capacity) script=scripts/event_stream.py; set -- capacity "$@" ;;
  *) echo "Use qa, capacity, event-qa or event-capacity" >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1
exec "${PYTHON_BIN:-python}" -u "$script" "$@"
