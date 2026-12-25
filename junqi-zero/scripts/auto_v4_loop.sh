#!/usr/bin/env bash
set -euo pipefail

# Unattended multi-stage RL loop for v4 Looped-Transformer (mlx_pg_v4.py).
# Features:
# - Promotes candidate to BEST_CKPT (refreshing KL anchor & milestone slot 0) only when ELO >= PROMOTE_MIN_ELO
# - Uses anti-rep eval_v4.py (1,000 paired games by default) so rep draws don't drown out real ELO deltas
# - Adaptive stall recovery: KL unlock -> low-variance 512+96 polish -> zero-KL escape -> clean early stop
# - Tracks scoreboard.csv + best_ckpt.txt + auto_loop.log under RUN_ROOT
# - Enforces MAX_HOURS wall-clock budget; wrap with `caffeinate -dimsu` on macOS overnight runs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JUNQI_ZERO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$JUNQI_ZERO_DIR"

# Auto-select venv Python + DYLD_LIBRARY_PATH if present (M1/M3 Max compatible)
if [[ -z "${PY:-}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PY=".venv/bin/python"
    unset CONDA_PREFIX || true
    export DYLD_LIBRARY_PATH="$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")"
  else
    PY="python"
  fi
fi

# --- Configurable parameters (override via env vars) ---
RUN_ROOT="${RUN_ROOT:-runs/m3max_v4_looped}"
START_CKPT="${START_CKPT:-$RUN_ROOT/pg1/latest.pt}"
TEACHER_CKPT="${TEACHER_CKPT:-runs/compare/g7_pg9_unlock.pt}"
DISTILL_CKPT="${DISTILL_CKPT:-$RUN_ROOT/distill_pg9.pt}"

START_STAGE="${START_STAGE:-2}"
MAX_HOURS="${MAX_HOURS:-10}"
MAX_STAGES="${MAX_STAGES:-20}"
MAX_STALL="${MAX_STALL:-4}"

INIT_LR="${INIT_LR:-3e-5}"
INIT_KL="${INIT_KL:-0.015}"
INIT_ENT="${INIT_ENT:-0.012}"
INIT_PG="${INIT_PG:-256}"
INIT_STEPS="${INIT_STEPS:-48}"
INIT_ITERS="${INIT_ITERS:-300}"
INIT_WILD="${INIT_WILD:-0.25}"

EVAL_PAIRS="${EVAL_PAIRS:-500}"          # 1000 paired games for promotion gate
LADDER_PAIRS="${LADDER_PAIRS:-200}"      # 400 paired games for K=1,3,6 ladder tracking
PROMOTE_MIN_ELO="${PROMOTE_MIN_ELO:-10.0}"
REGRESS_ELO="${REGRESS_ELO:--10.0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$RUN_ROOT"
LOG_FILE="$RUN_ROOT/auto_loop.log"
SCOREBOARD="$RUN_ROOT/scoreboard.csv"
BEST_FILE="$RUN_ROOT/best_ckpt.txt"

log() {
  local ts
  ts="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "[$ts] $*" | tee -a "$LOG_FILE"
}

if [[ "$DRY_RUN" != "1" && ! -f "$START_CKPT" ]]; then
  log "ERROR: START_CKPT not found: $START_CKPT"
  exit 1
fi

if [[ ! -f "$SCOREBOARD" ]]; then
  echo "stage,timestamp,decision,mode,pg,steps,iters,lr,kl,ent,wild,elo_vs_best,rep_vs_best,mut_vs_best,elo_vs_teacher,elo_k6_vs_k3,elo_k1_vs_k3,best_ckpt" > "$SCOREBOARD"
fi

# Helper: float arithmetic via python (no bc dependency, zero locale surprises)
fmath() {
  "$PY" -c "import sys; print(f'{eval(sys.argv[1]):.6g}')" "$1"
}
fge() {
  "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "$1" "$2"
}
fle() {
  "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$1" "$2"
}
read_json_metric() {
  local path="$1" expr="$2"
  "$PY" -c "
import json, sys
d = json.loads(open(sys.argv[1]).read())
print(eval(sys.argv[2], {'d': d}))
" "$path" "$expr"
}

BEST_CKPT="$START_CKPT"
echo "$BEST_CKPT" > "$BEST_FILE"

CUR_LR="$INIT_LR"
CUR_KL="$INIT_KL"
CUR_ENT="$INIT_ENT"
CUR_PG="$INIT_PG"
CUR_STEPS="$INIT_STEPS"
CUR_ITERS="$INIT_ITERS"
CUR_WILD="$INIT_WILD"
CUR_MODE="climb"
STALL=0

START_EPOCH="$(date +%s)"
MAX_SECS="$(fmath "int(${MAX_HOURS} * 3600)")"

log "=== Auto v4 Loop START ==="
log "PY=$PY | RUN_ROOT=$RUN_ROOT | START_CKPT=$START_CKPT | TEACHER=$TEACHER_CKPT"
log "Budget=${MAX_HOURS}h | MAX_STAGES=$MAX_STAGES | EVAL_PAIRS=$EVAL_PAIRS (2x games) | PROMOTE>=+${PROMOTE_MIN_ELO} | REGRESS<=${REGRESS_ELO}"

stage="$START_STAGE"
ran=0

while (( ran < MAX_STAGES )); do
  now_epoch="$(date +%s)"
  elapsed=$((now_epoch - START_EPOCH))
  remaining=$((MAX_SECS - elapsed))
  if (( remaining < 600 && ran > 0 )); then
    log "Time budget nearly exhausted (${remaining}s left). Stopping cleanly."
    break
  fi

  stage_dir="$RUN_ROOT/pg${stage}"
  cand_ckpt="$stage_dir/latest.pt"
  seed=$((2026 + stage * 100))
  mkdir -p "$stage_dir"

  log "----------------------------------------------------------------"
  log "STAGE pg${stage} | mode=$CUR_MODE | stall=$STALL | resume=$BEST_CKPT"
  log "Params: pg=$CUR_PG steps=$CUR_STEPS iters=$CUR_ITERS lr=$CUR_LR kl=$CUR_KL ent=$CUR_ENT wild=$CUR_WILD seed=$seed"

  train_cmd=(
    "$PY" -u -m junqi_zero.mlx_pg_v4
    --resume "$BEST_CKPT"
    --run-dir "$stage_dir"
    --iterations "$CUR_ITERS"
    --parallel-games "$CUR_PG"
    --batch-size 1024
    --ppo-epochs 1
    --max-steps-per-iter "$CUR_STEPS"
    --lr "$CUR_LR"
    --min-lr-ratio 0.25
    --kl-coef "$CUR_KL"
    --entropy-coef "$CUR_ENT"
    --k-per-iter 1
    --recent-pool-prob 0.30
    --recent-pool-size 4
    --snapshot-every 15
    --milestone-pool-prob 0.20
    --max-milestones 4
    --milestone-every 30
    --wildcard-prob "$CUR_WILD"
    --eval-every 60
    --eval-pairs 100
    --save-every 50
    --seed "$seed"
  )

  if [[ "$DRY_RUN" == "1" ]]; then
    log "[DRY_RUN] ${train_cmd[*]}"
    elo_vs_best="12.5"
    rep_vs_best="120"
    mut_vs_best="8"
    elo_vs_teacher="15.0"
    elo_k6="18.0"
    elo_k1="-14.0"
  else
    "${train_cmd[@]}" 2>&1 | tee -a "$stage_dir/train.log"

    # 1) Promotion gate: candidate(K=3) vs BEST_CKPT(K=3), 1000 paired games, anti-rep, NO mutual draw
    #    (avoids 35%-42% handshake draws compressing ELO_vs_BEST and hiding real breakthroughs like pg12)
    gate_json="$stage_dir/eval_vs_best.json"
    "$PY" -m junqi_zero.eval_v4 \
      --v4 "$cand_ckpt" \
      --vs "$BEST_CKPT" \
      --loops 3 \
      --loops-b 3 \
      --skip-ladder \
      --pairs "$EVAL_PAIRS" \
      --seed "$((9000 + stage * 50))" \
      --json-out "$gate_json" 2>&1 | tee -a "$stage_dir/eval.log"

    elo_vs_best="$(read_json_metric "$gate_json" "round(d['vs']['3']['elo'], 2)")"
    rep_vs_best="$(read_json_metric "$gate_json" "d['vs']['3']['rep']")"

    # 2) Depth ladder check (K=1,3,6, mutual_draw + anti-rep) — also monitors mutual-draw rate
    ladder_json="$stage_dir/eval_ladder.json"
    "$PY" -m junqi_zero.eval_v4 \
      --v4 "$cand_ckpt" \
      --loops 1,3,6 \
      --ref-loop 3 \
      --mutual-draw \
      --pairs "$LADDER_PAIRS" \
      --seed "$((19000 + stage * 50))" \
      --json-out "$ladder_json" 2>&1 | tee -a "$stage_dir/eval.log"

    elo_k6="$(read_json_metric "$ladder_json" "round(d['ladder']['6']['elo'], 2)")"
    elo_k1="$(read_json_metric "$ladder_json" "round(d['ladder']['1']['elo'], 2)")"
    mut_vs_best="$(read_json_metric "$ladder_json" "d['ladder']['6']['mutual']")"

    # 3) Optional benchmark vs v3 teacher (g7_pg9_unlock, no mutual draw)
    elo_vs_teacher="NA"
    if [[ -f "$TEACHER_CKPT" ]]; then
      teacher_json="$stage_dir/eval_vs_teacher.json"
      "$PY" -m junqi_zero.eval_v4 \
        --v4 "$cand_ckpt" \
        --vs "$TEACHER_CKPT" \
        --loops 3 \
        --skip-ladder \
        --pairs "$EVAL_PAIRS" \
        --seed "$((29000 + stage * 50))" \
        --json-out "$teacher_json" 2>&1 | tee -a "$stage_dir/eval.log"
      elo_vs_teacher="$(read_json_metric "$teacher_json" "round(d['vs']['3']['elo'], 2)")"
    fi
  fi

  # Decide promotion & next stage hyperparameters
  if fge "$elo_vs_best" "$PROMOTE_MIN_ELO"; then
    decision="PROMOTE"
    BEST_CKPT="$cand_ckpt"
    echo "$BEST_CKPT" > "$BEST_FILE"
    STALL=0
    CUR_MODE="climb"
    CUR_PG="$INIT_PG"
    CUR_STEPS="$INIT_STEPS"
    CUR_ITERS="$INIT_ITERS"
    CUR_WILD="$INIT_WILD"
    CUR_LR="$(fmath "max(1.0e-5, $CUR_LR * 0.92)")"
    CUR_KL="$(fmath "max(0.01, $CUR_KL)")"
    CUR_ENT="$INIT_ENT"
  elif fle "$elo_vs_best" "$REGRESS_ELO"; then
    decision="REJECT_REGRESS"
    STALL=$((STALL + 1))
    CUR_MODE="rollback"
    CUR_PG="$INIT_PG"
    CUR_STEPS="$INIT_STEPS"
    CUR_ITERS="$INIT_ITERS"
    CUR_WILD="$INIT_WILD"
    CUR_LR="$(fmath "max(8.0e-6, $CUR_LR * 0.6)")"
    CUR_KL="$(fmath "min(0.03, $CUR_KL + 0.005)")"
    CUR_ENT="$INIT_ENT"
  else
    decision="HOLD_STALL"
    STALL=$((STALL + 1))
    if (( STALL == 1 )); then
      CUR_MODE="kl_unlock"
      CUR_PG=256
      CUR_STEPS=48
      CUR_ITERS=300
      CUR_KL="$(fmath "max(0.005, $CUR_KL * 0.5)")"
      CUR_ENT="0.015"
      CUR_LR="$(fmath "min(3.5e-5, max(1.8e-5, $CUR_LR * 1.15))")"
      CUR_WILD="0.25"
    elif (( STALL == 2 )); then
      CUR_MODE="lowvar_polish"
      CUR_PG=512
      CUR_STEPS=96
      CUR_ITERS=250
      CUR_KL="0.01"
      CUR_ENT="0.008"
      CUR_LR="$(fmath "max(1.0e-5, $CUR_LR * 0.70)")"
      CUR_WILD="0.30"
    elif (( STALL == 3 )); then
      CUR_MODE="zero_kl_escape"
      CUR_PG=256
      CUR_STEPS=48
      CUR_ITERS=300
      CUR_KL="0.0"
      CUR_ENT="0.015"
      CUR_LR="2.0e-5"
      CUR_WILD="0.35"
    fi
  fi

  ts_now="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "pg${stage},${ts_now},${decision},${CUR_MODE},${CUR_PG},${CUR_STEPS},${CUR_ITERS},${CUR_LR},${CUR_KL},${CUR_ENT},${CUR_WILD},${elo_vs_best},${rep_vs_best},${mut_vs_best},${elo_vs_teacher},${elo_k6},${elo_k1},${BEST_CKPT}" >> "$SCOREBOARD"
  log "RESULT pg${stage}: $decision | vsBest=${elo_vs_best} (rep=${rep_vs_best}, mut=${mut_vs_best}) | vsTeacher=${elo_vs_teacher} | K6=${elo_k6} K1=${elo_k1} | next=$CUR_MODE stall=$STALL"

  if (( STALL >= MAX_STALL )); then
    log "Reached MAX_STALL=$MAX_STALL without clear improvement. Plateau confirmed — stopping cleanly."
    break
  fi

  stage=$((stage + 1))
  ran=$((ran + 1))
done

# Optional final cumulative check vs distill_pg9.pt
if [[ "$DRY_RUN" != "1" && -f "$DISTILL_CKPT" && -f "$BEST_CKPT" ]]; then
  log "=== Final Cumulative Eval: BEST vs $DISTILL_CKPT ==="
  "$PY" -m junqi_zero.eval_v4 \
    --v4 "$BEST_CKPT" \
    --vs "$DISTILL_CKPT" \
    --loops 1,3,6 \
    --loops-b 3 \
    --skip-ladder \
    --mutual-draw \
    --pairs "$EVAL_PAIRS" \
    --seed 99000 \
    --json-out "$RUN_ROOT/final_vs_distill.json" 2>&1 | tee -a "$LOG_FILE"
fi

log "=== Auto v4 Loop DONE | BEST_CKPT=$BEST_CKPT ==="
log "Scoreboard: $SCOREBOARD"
