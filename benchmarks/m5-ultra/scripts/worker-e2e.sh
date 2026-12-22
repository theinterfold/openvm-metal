#!/usr/bin/env bash
# End-to-end timing of the OpenVM worker's `prove` (application proof, leaf/internal aggregation, root,
# Halo2 EVM proof, then seal and journal checks), as used for METAL.md.
#
# Usage: worker-e2e.sh MODE...
#   up             worker built on upstream stark-backend v2.0.1 ($WORKER_UP)
#   hz             the same worker built on this fork, OPENVM_METAL=1 ($WORKER_METAL)
#   par<G>-w<N>    worker/parallel-prover ($WORKER_PAR) with a G GiB segment budget and N workers,
#                  e.g. par8-w4, par32-w4; G other than 8 reads $CONFIG_DIR/prover-<G>g.json
# Environment: CONFIG (worker config for 8 GiB), CONFIG_DIR, FIXTURE (dir with input.bin, journal.bin),
# OUT (result dir), WORKER_UP, WORKER_METAL, WORKER_PAR (binaries).
set -uo pipefail
: "${CONFIG:?worker config JSON}" "${FIXTURE:?dir with input.bin and journal.bin}"
CONFIG_DIR="${CONFIG_DIR:-$(dirname "$CONFIG")}"
OUT="${OUT:-worker-e2e-$(date +%s)}"
mkdir -p "$OUT"
status=0
for m in "$@"; do
  CFG="$CONFIG"
  case $m in
    up) BIN="${WORKER_UP:?}"; ENV=(OPENVM_METAL=0) ;;
    hz) BIN="${WORKER_METAL:?}"; ENV=(OPENVM_METAL=1 OPENVM_METAL_POOL_GIB=4) ;;
    par*)
      budget=${m#par}; budget=${budget%%-*}; w=${m##*-w}
      BIN="${WORKER_PAR:?}"
      ENV=(OPENVM_METAL=1 OPENVM_METAL_POOL_GIB=4 PROVE_WORKERS=$w)
      [ "$budget" != 8 ] && CFG="$CONFIG_DIR/prover-${budget}g.json" ;;
    *) echo "unknown mode $m" >&2; exit 2 ;;
  esac
  echo "$(date -u +%H:%M:%S) $m start; load $(sysctl -n vm.loadavg)" | tee -a "$OUT/progress.txt"
  start=$(date +%s)
  env "${ENV[@]}" /usr/bin/time -l "$BIN" prove "$CFG" "$FIXTURE/input.bin" "$FIXTURE/journal.bin" "$OUT/seal-$m.bin" \
    2>&1 | while IFS= read -r line; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$line"; done > "$OUT/$m.txt"
  rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && status=1
  echo "$(date -u +%H:%M:%S) $m exit $rc, wall $(( $(date +%s) - start )) s; load $(sysctl -n vm.loadavg)" | tee -a "$OUT/progress.txt"
  grep -E "OpenVM:|maximum resident|peak memory footprint" "$OUT/$m.txt" | sed 's/^/    /' | tee -a "$OUT/progress.txt"
done
# Fail when any mode failed; the other modes still ran and logged.
exit "$status"
