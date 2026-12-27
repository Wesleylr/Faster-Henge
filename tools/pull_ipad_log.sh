#!/usr/bin/env bash
set -euo pipefail

DEVICE="${HENGE_DEVICE:-00008103-001511AC0A20801E}"
BUNDLE_ID="${HENGE_BUNDLE_ID:-com.lirui.henge}"
SOURCE="${HENGE_LOG_SOURCE:-Documents/henge.log}"
OUT="/tmp/henge_ipad_latest.log"
TIMESTAMPED=0
TAIL_LINES=25
OPEN_AFTER=0

usage() {
  cat <<'EOF'
Usage: pull_ipad_log.sh [options] [output_path]

Pull Henge's Documents/henge.log from the paired iPad via devicectl.

Options:
  -o, --out PATH       Destination log file (default: /tmp/henge_ipad_latest.log)
  -t, --timestamp      Save as /tmp/henge_ipad_YYYYMMDD_HHMMSS.log and update /tmp/henge_ipad_latest.log
  -d, --device UDID    Target iPad UDID (default: $HENGE_DEVICE or 00008103-001511AC0A20801E)
  -b, --bundle ID      App bundle identifier (default: $HENGE_BUNDLE_ID or com.lirui.henge)
  -s, --source PATH    Path inside appDataContainer (default: Documents/henge.log)
  -n, --tail N         Print last N lines after pulling (default: 25; 0 to disable)
      --open           Open the pulled log file after download
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--out)
      OUT="$2"
      shift 2
      ;;
    -t|--timestamp)
      TIMESTAMPED=1
      shift
      ;;
    -d|--device)
      DEVICE="$2"
      shift 2
      ;;
    -b|--bundle)
      BUNDLE_ID="$2"
      shift 2
      ;;
    -s|--source)
      SOURCE="$2"
      shift 2
      ;;
    -n|--tail)
      TAIL_LINES="$2"
      shift 2
      ;;
    --open)
      OPEN_AFTER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      OUT="$1"
      shift
      ;;
  esac
done

if [[ "$TIMESTAMPED" -eq 1 ]]; then
  OUT="/tmp/henge_ipad_$(date +%Y%m%d_%H%M%S).log"
fi

mkdir -p "$(dirname "$OUT")"
TMP_OUT="$(mktemp "${OUT}.tmp.XXXXXX")"
trap 'rm -f "$TMP_OUT"' EXIT

xcrun devicectl device copy from \
  --device "$DEVICE" \
  --domain-type appDataContainer \
  --domain-identifier "$BUNDLE_ID" \
  --source "$SOURCE" \
  --destination "$TMP_OUT"

mv -f "$TMP_OUT" "$OUT"
trap - EXIT

if [[ "$TIMESTAMPED" -eq 1 ]]; then
  cp -f "$OUT" /tmp/henge_ipad_latest.log
fi

LINES="$(wc -l < "$OUT" | tr -d ' ')"
SIZE="$(ls -lh "$OUT" | awk '{print $5}')"
echo "Saved: $OUT ($SIZE, $LINES lines)"

if [[ "$TAIL_LINES" -gt 0 ]]; then
  echo "--- tail -n $TAIL_LINES ---"
  tail -n "$TAIL_LINES" "$OUT"
fi

if [[ "$OPEN_AFTER" -eq 1 ]]; then
  open "$OUT"
fi
