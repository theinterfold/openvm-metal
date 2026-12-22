#!/usr/bin/env bash
# End-to-end timing of the OpenVM worker's `prove` (application proof, leaf/internal aggregation, root,
# Halo2 EVM proof, then seal and journal checks), as used for METAL.md.
#
# Usage: worker-e2e.sh MODE...
#   up             worker built on upstream stark-backend v2.0.1 ($WORKER_UP)
#   hz             the same worker built on this fork, OPENVM_METAL=1 ($WORKER_METAL)
#   par<G>-w<N>[-p<P>][-g<K>][-n<E>]
#                  worker/parallel-prover ($WORKER_PAR) with a G GiB segment budget, N workers, a
#                  P GiB buffer pool (default 4), K segment proofs at once (default 1) and a ready
#                  aggregation node first after E segments (default 0: never while segments wait),
#                  e.g. par8-w4, par32-w3-p48, par32-w3-p48-g1-n2; G other than 8 reads
#                  $CONFIG_DIR/prover-<G>g.json
# Environment: CONFIG (worker config for 8 GiB), CONFIG_DIR, FIXTURE (dir with input.bin, journal.bin),
# OUT (result dir), WORKER_UP, WORKER_METAL, WORKER_PAR (binaries). Other variables, such as
# OPENVM_ROOT_PK, reach the worker.
set -uo pipefail
: "${CONFIG:?worker config JSON}" "${FIXTURE:?dir with input.bin and journal.bin}"
CONFIG_DIR="${CONFIG_DIR:-$(dirname "$CONFIG")}"
OUT="${OUT:-worker-e2e-$(date +%s)}"
PAR='^par([0-9]+)-w([0-9]+)(-p([0-9]+))?(-g([0-9]+))?(-n([0-9]+))?$'

# Sets BIN, ENV and CFG for a mode.
select_mode() {
  CFG="$CONFIG"
  if [ "$1" = up ]; then
    BIN="${WORKER_UP:?}"; ENV=(OPENVM_METAL=0)
  elif [ "$1" = hz ]; then
    BIN="${WORKER_METAL:?}"; ENV=(OPENVM_METAL=1 OPENVM_METAL_POOL_GIB=4)
  elif [[ "$1" =~ $PAR ]]; then
    BIN="${WORKER_PAR:?}"
    ENV=(OPENVM_METAL=1 "PROVE_WORKERS=${BASH_REMATCH[2]}" "OPENVM_METAL_POOL_GIB=${BASH_REMATCH[4]:-4}"
      "PROVE_PROOFS=${BASH_REMATCH[6]:-1}" "PROVE_NODE_EVERY=${BASH_REMATCH[8]:-0}")
    [ "${BASH_REMATCH[1]}" = 8 ] || CFG="$CONFIG_DIR/prover-${BASH_REMATCH[1]}g.json"
  else
    echo "unknown mode $1" >&2
    exit 2
  fi
}

[ $# -gt 0 ] || { echo "no mode given" >&2; exit 2; }
# Every mode is checked before the first one runs.
for m in "$@"; do select_mode "$m"; done
mkdir -p "$OUT"

# The timed run in progress: `time`, whose only child is the worker.
timer=
interrupted() {
  if [ -n "$timer" ]; then
    pkill -TERM -P "$timer"
    wait "$timer"
  fi
  exit 130
}
trap interrupted INT TERM

stamp() { while IFS= read -r line; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$line"; done; }

status=0
for m in "$@"; do
  select_mode "$m"
  echo "$(date -u +%H:%M:%S) $m start; load $(sysctl -n vm.loadavg)" | tee -a "$OUT/progress.txt"
  start=$(date +%s)
  pipe="$OUT/.$m.pipe"
  rm -f "$pipe"
  mkfifo "$pipe" || exit 1
  stamp < "$pipe" > "$OUT/$m.txt" &
  stamper=$!
  env "${ENV[@]}" /usr/bin/time -l "$BIN" prove "$CFG" "$FIXTURE/input.bin" "$FIXTURE/journal.bin" "$OUT/seal-$m.bin" \
    > "$pipe" 2>&1 &
  timer=$!
  wait "$timer"
  rc=$?
  timer=
  wait "$stamper"
  rm -f "$pipe"
  [ "$rc" -ne 0 ] && status=1
  echo "$(date -u +%H:%M:%S) $m exit $rc, wall $(( $(date +%s) - start )) s; load $(sysctl -n vm.loadavg)" | tee -a "$OUT/progress.txt"
  grep -E "OpenVM:|maximum resident|peak memory footprint" "$OUT/$m.txt" | sed 's/^/    /' | tee -a "$OUT/progress.txt"
done
# Fail when any mode failed; the other modes still ran and logged.
exit "$status"
