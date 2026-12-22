#!/usr/bin/env bash
# End to end: the production worker `interfold-openvm-prover prove` (app proof, leaf/internal aggregation,
# root, Halo2 EVM proof, seal + journal verification) on the CRISP n3 fixture, built twice from the same source:
# upstream stark-backend (CPU) and the openvm-metal fork with OPENVM_METAL=1. Takes the proof lock.
# Usage: worker-e2e.sh [hz|up]...   (default: hz up)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SP="$HOME/Documents/zk/studio-prover"
FX="$SP/fixtures/n3/execute"
OUT="$ROOT/results/worker-e2e-$(date +%s)"
MODES=("${@:-hz up}"); [ $# -eq 0 ] && MODES=(hz up)
mkdir -p "$OUT"
for f in "$HOME"/.crisp-cover-prover/state/e3-*; do [ -e "$f" ] && { echo "live round, refusing" >&2; exit 1; }; done
mkdir /tmp/guest-avail-proof.lock || { echo "proof lock held" >&2; exit 1; }
echo $$ > /tmp/guest-avail-proof.lock/pid
trap 'pkill -f "openvm-prover prove $SP|parallel-prover prove " ; rm -rf /tmp/guest-avail-proof.lock' EXIT
trap 'exit 143' TERM INT
for m in "${MODES[@]}"; do
  # par<budget>-w<workers>: parallel worker (segments + leaves), e.g. par8-w4, par16-w4, par32-w2.
  CFG="$SP/prover.json"
  case $m in
    up) BIN="$ROOT/target-worker-up/release/interfold-openvm-prover"; ENV=(OPENVM_METAL=0) ;;
    hz) BIN="$ROOT/target-worker-hz/release/interfold-openvm-prover"; ENV=(OPENVM_METAL=1 OPENVM_METAL_POOL_GIB=4) ;;
    par*)
      budget=${m#par}; budget=${budget%%-*}; w=${m##*-w}
      BIN="$ROOT/target-worker-hz-par/release/interfold-openvm-prover"
      ENV=(OPENVM_METAL=1 OPENVM_METAL_POOL_GIB=4 PROVE_WORKERS=$w)
      [ "$budget" != 8 ] && CFG="$ROOT/experiments/prover-${budget}g.json" ;;
  esac
  # new<budget>-w<workers>-p<pool GiB>[-g<proofs at once>]: the merged branch, e.g. new32-w4-p48-g1. The root key cache
  # stays under results/, not next to the production keys.
  case $m in
    new*)
      IFS=- read -r b w p g <<< "$m"
      BIN="${NEW_BIN:-$ROOT/target-worker-new/release/openvm-metal-parallel-prover}"
      ENV=(OPENVM_METAL=1 OPENVM_METAL_POOL_GIB=${p#p} PROVE_WORKERS=${w#w} PROVE_PROOFS="${g#g}" OPENVM_ROOT_PK="$ROOT/results/root-pk-cache-${b#new}")
      CFG="$SP/prover.json"; [ "${b#new}" != 8 ] && CFG="$ROOT/experiments/prover-${b#new}g.json" ;;
  esac
  echo "$(date -u +%H:%M:%S) $m start; load $(sysctl -n vm.loadavg)" | tee -a "$OUT/progress.log"
  start=$(date +%s)
  env "${ENV[@]}" /usr/bin/time -l "$BIN" prove "$CFG" "$FX/input.bin" "$FX/journal.bin" "$OUT/seal-$m.bin" \
    2>&1 | while IFS= read -r line; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$line"; done > "$OUT/$m.log"
  rc=${PIPESTATUS[0]}
  echo "$(date -u +%H:%M:%S) $m exit $rc, wall $(( $(date +%s) - start )) s; load $(sysctl -n vm.loadavg)" | tee -a "$OUT/progress.log"
  grep -E "OpenVM:|maximum resident" "$OUT/$m.log" | sed 's/^/    /' | tee -a "$OUT/progress.log"
done
echo "$OUT"
