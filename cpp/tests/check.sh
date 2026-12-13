#!/usr/bin/env bash
# Regression check of the library against stored fingerprints: scripted solver sessions (all four demo scenes, load
# and region drags, packed and f32 work vectors), rendered images and the recorder's composited frames.
#   cpp/tests/check.sh [build dir] [--update]        default build dir: cpp/build/ref
# Fingerprints depend on the Dawn revision and GPU driver (see cpp/README.md).
# --update rewrites them after an intended change. The numerical tests are portable.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${1:-$HERE/../build/ref}"; [ "${1:-}" = "--update" ] && BUILD="$HERE/../build/ref"
UPDATE=0; for a in "$@"; do [ "$a" = "--update" ] && UPDATE=1; done
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$HERE/golden"
checker="$BUILD/apps/topopt_solver_check"
python3 "$HERE/hierarchy.py" "$checker"
fail=0
check() {  # name, file with the new fingerprints
  if grep -Eq 'WebGPU error|device lost' "$TMP/error"; then cat "$TMP/error" >&2; exit 1; fi
  [ -s "$2" ] || { echo "no fingerprints for $1" >&2; exit 1; }
  if [ "$UPDATE" = 1 ]; then cp "$2" "$HERE/golden/$1.txt"; echo "updated  $1"
  elif cmp -s "$2" "$HERE/golden/$1.txt"; then echo "ok       $1"
  else echo "DIFFERS  $1"; diff "$2" "$HERE/golden/$1.txt" | head -4 || true; fail=1; fi
}
for c in "$HERE"/cases/*.txt; do
  name="$(basename "$c" .txt)"
  if ! "$checker" "$c" "$TMP" > "$TMP/result" 2>"$TMP/error"; then
    echo "failed   $name" >&2
    cat "$TMP/error" >&2
    exit 1
  fi
  grep '^hash ' "$TMP/result" > "$TMP/$name.out"
  check "$name" "$TMP/$name.out"
done
# (the recorder plays like the page; a fixed number of updates per frame instead of the page's policy, which depends
# on the GPU's timings)
"$BUILD/apps/headless/topopt_record" --n 32 --size 320x180 --k 2 --out "$TMP/rec.mp4" --frame-hashes "$TMP/recorder_64x32x32_320x180.out" >/dev/null 2>"$TMP/error" || { cat "$TMP/error" >&2; exit 1; }
check recorder_64x32x32_320x180 "$TMP/recorder_64x32x32_320x180.out"
# Dense, one update per frame.
"$BUILD/apps/headless/topopt_record" --n 32 --size 320x180 --k 1 --sparse 0 --coarse-start 0 --coarse-on-move 0 --out "$TMP/rec.mp4" \
  --frame-hashes "$TMP/recorder_plain_64x32x32_320x180.out" >/dev/null 2>"$TMP/error" || { cat "$TMP/error" >&2; exit 1; }
check recorder_plain_64x32x32_320x180 "$TMP/recorder_plain_64x32x32_320x180.out"
[ "$fail" = 0 ] && echo "all fingerprints match" || { echo "fingerprints differ"; exit 1; }
