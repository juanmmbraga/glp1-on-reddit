#!/bin/bash
# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/launch_pod.sh. Copied for the public repository on 15 Dec 2026; not run again after copying.
# launch_pod.sh - runs Task L then Task S of the open-model job on one rented card (RunPod), from this Mac. Modelled on
# 3_abstract_screening_on_rented_gpu.sh (same ssh/rsync helpers, Ollama 0.40.3, copy back every minute, sha1 check of the
# Mac's copy, then the pod deletes itself with runpodctl). No model on the Mac.
# Usage: [env] bash launch_pod.sh STEP NAME HOST PORT MODEL
#   STEP = trial (3 L papers, 2 S papers; KEEP_POD=1 is forced: the machine stays on and keeps costing) | full (everything left; the pod deletes itself at the end)
#   NAME = pod name (separate folder on this Mac: runs/NAME/STEP)
# env: THINK (medium|true) CTX_L PRED_L COPIES_L CTX_S PRED_S COPIES_S MAXCH_S THREADS PHASES (default "L S") WATCHDOG_MIN (trial only, default 180)
set -uo pipefail
STEP=$1; NAME=$2; HOST=$3; PORT=$4; MODEL=$5
BASE=~/glp1_local/open_models_30nov
KEY="$HOME/.ssh/id_ed25519"; DIR=/workspace/open30
THINK=${THINK:-medium}; CTX_L=${CTX_L:-32768}; PRED_L=${PRED_L:-12000}; COPIES_L=${COPIES_L:-3}
CTX_S=${CTX_S:-65536}; PRED_S=${PRED_S:-12000}; COPIES_S=${COPIES_S:-2}; MAXCH_S=${MAXCH_S:-120000}; THREADS=${THREADS:-6}
PHASES=${PHASES:-"L S"}; WATCHDOG_MIN=${WATCHDOG_MIN:-180}
KEEP_POD=0; TL=""; TS=""; [ "$STEP" = trial ] && { KEEP_POD=1; TL="--trial 3"; TS="--trial 2"; }
RUN="${STEP}_$(echo "$MODEL" | tr -c 'A-Za-z0-9\n' '_')"
pod() { ssh -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p "$PORT" -i "$KEY" "root@$HOST" "$@"; }
sync() { rsync -az -e "ssh -p $PORT -i $KEY" "$@"; }
LOCAL="$BASE/runs/$NAME/$STEP"; mkdir -p "$LOCAL/out"
if [ "$STEP" = trial ]; then EXP_L=2; EXP_S=2; else EXP_L=124; EXP_S=26; fi
case " $PHASES " in *" L "*) ;; *) EXP_L=0;; esac; case " $PHASES " in *" S "*) ;; *) EXP_S=0;; esac
nok() { cat "$LOCAL"/out/raw_$1_share*.jsonl 2>/dev/null | python3 -c "import sys,json; print(len({json.loads(l)['id'] for l in sys.stdin if l.strip() and json.loads(l).get('ok')}))"; }
pod "mkdir -p $DIR/scripts $DIR/inputs $DIR/out/$STEP $DIR/logs" || { echo "cannot reach the machine"; exit 1; }
sync "$BASE/scripts/run_task.py" "$BASE/scripts/pod_setup.sh" "root@$HOST:$DIR/scripts/"
sync "$BASE/inputs/l_spec.json" "$BASE/inputs/labels_inputs.jsonl" "$BASE/inputs/cards_inputs.jsonl" "$BASE/inputs/card_prompt_head.txt" "root@$HOST:$DIR/inputs/"
sync "$LOCAL/out/" "root@$HOST:$DIR/out/$STEP/" 2>/dev/null   # answers the Mac already has (resume)

pod "cat > $DIR/restart_server.sh" <<'EOF'
#!/bin/bash
# restart_server.sh NUMPAR : (re)starts Ollama with that many parallel slots (playbook 4.2/4.3: kill by exact name, from a file)
pkill -x ollama; pkill -x llama-server; pkill -x ollama-runner; sleep 3
export OLLAMA_MODELS=/workspace/ollama_models OLLAMA_NOPRUNE=1 OLLAMA_NUM_PARALLEL=$1 OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >>/workspace/open30/logs/ollama.log 2>&1 &
until curl -s http://127.0.0.1:11434 >/dev/null; do sleep 1; done
EOF
pod "cat > $DIR/run_$RUN.sh" <<EOF
#!/bin/bash
cd $DIR
echo \$\$ > logs/run_$RUN.pid
event() { echo "\$(date '+%F %T') \$*" | tee -a logs/events.log; }
event "step $STEP started (model $MODEL, think $THINK)"
[ "$STEP" = full ] && touch logs/full_started
bash scripts/pod_setup.sh $MODEL
grep -q "ERROR" logs/events.log && { event "ERROR ($RUN): setup failed"; exit 1; }
event "ollama \$(ollama -v 2>&1 | tail -1)"
event "digest \$(curl -s http://127.0.0.1:11434/api/tags | python3 -c 'import json,sys; print([(m["name"],m["digest"]) for m in json.load(sys.stdin)["models"]])')"
event "gpu \$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
pgrep -x nvidia-smi >/dev/null || nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 >>logs/gpu.csv 2>&1 &
for PH in $PHASES; do
  if [ \$PH = L ]; then C=$COPIES_L; CTX=$CTX_L; PRED=$PRED_L; EX="$TL"; else C=$COPIES_S; CTX=$CTX_S; PRED=$PRED_S; EX="--max-chars $MAXCH_S $TS"; fi
  bash restart_server.sh \$C
  event "phase \$PH started: \$C copies, num_ctx \$CTX, num_predict \$PRED"
  for PASS in 1 2; do
    [ \$PASS = 2 ] && event "phase \$PH: second pass for papers that failed (resume skips the finished ones)"
    for k in \$(seq \$C); do
      python3 -u scripts/run_task.py \$PH --model $MODEL --think $THINK --out out/$STEP --share \$k/\$C --num-ctx \$CTX --num-predict \$PRED --threads $THREADS \$EX >>logs/${STEP}_\${PH}_\$k.log 2>&1 &
    done
    sleep 5; while pgrep -f "[r]un_task.py \$PH --model" >/dev/null; do sleep 5; done
  done
  ( sleep 150; echo "== ollama ps \$(date +%T)"; ollama ps; pgrep -fa "[l]lama-server|[o]llama.*runner" | grep -o "\-np [0-9]*"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; \
    grep -E "nr_periods|nr_throttled" /sys/fs/cgroup/cpu.stat 2>/dev/null ) >>logs/${STEP}_\${PH}_ps.txt 2>&1 &
  event "phase \$PH ended"
done
event "Run ended ($RUN)"
if [ "$KEEP_POD" = 1 ]; then
  ( sleep $((WATCHDOG_MIN*60)); [ -f logs/full_started ] || { export \$(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs); echo "\$(date '+%F %T') watchdog: no full run after $WATCHDOG_MIN min, stopping the machine" >>logs/events.log; runpodctl stop pod "\$RUNPOD_POD_ID" >>logs/events.log 2>&1; } ) >/dev/null 2>&1 &
fi
for i in \$(seq 360); do [ -f logs/mac_has_everything_$RUN ] && break; sleep 10; done
if [ "$KEEP_POD" = 1 ] && [ -f logs/mac_has_everything_$RUN ]; then
  event "The Mac confirmed the copy. Keeping the machine for the next step."
  exit 0
fi
export \$(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
if [ -f logs/mac_has_everything_$RUN ]; then
  event "The Mac confirmed the copy. Terminating the machine."
  runpodctl remove pod "\$RUNPOD_POD_ID" >>logs/events.log 2>&1 || runpodctl stop pod "\$RUNPOD_POD_ID"
else
  event "No confirmation from the Mac. Stopping the machine (not deleting it)."
  runpodctl stop pod "\$RUNPOD_POD_ID" >>logs/events.log 2>&1
fi
EOF
pod "cd $DIR && { grep -qF 'Run ended ($RUN)' logs/events.log 2>/dev/null || { [ -f logs/run_$RUN.pid ] && kill -0 \$(cat logs/run_$RUN.pid) 2>/dev/null; } || (setsid nohup bash run_$RUN.sh >logs/run_$RUN.out 2>&1 </dev/null &); }"
echo "$(date '+%F %T') $STEP running on $HOST ($NAME): $MODEL"

copy() {
  sync "root@$HOST:$DIR/out/$STEP/" "$LOCAL/out/" 2>/dev/null
  mkdir -p "$LOCAL/logs"; sync --exclude 'ollama*.log' "root@$HOST:$DIR/logs/" "$LOCAL/logs/" 2>/dev/null
  sync "root@$HOST:$DIR/logs/ollama.log" "$LOCAL/logs/ollama.log" 2>/dev/null
}
treehash() { find . -type f | sort | xargs shasum | shasum | cut -d' ' -f1; }
until pod "grep -qF 'Run ended ($RUN)' $DIR/logs/events.log || grep -qF 'ERROR ($RUN)' $DIR/logs/events.log"; do
  copy; echo "$(date +%T) papers answered (ok) on the Mac: L $(nok L) of $EXP_L, S $(nok S) of $EXP_S"
  sleep 60
done
for try in 1 2 3 4 5 6 7 8 9 10; do
  copy
  remote=$(pod "cd $DIR/out/$STEP && find . -type f | sort | xargs sha1sum | sha1sum" | cut -d' ' -f1)
  here=$(cd "$LOCAL/out" && find . -type f | sort | xargs shasum | shasum | cut -d' ' -f1)
  if [ -n "$remote" ] && [ "$remote" = "$here" ] && [ "$(nok L)" = "$EXP_L" ] && [ "$(nok S)" = "$EXP_S" ]; then
    pod "touch $DIR/logs/mac_has_everything_$RUN" && if [ "$KEEP_POD" = 1 ]; then echo "$(date '+%F %T') copy confirmed; the machine STAYS ON and keeps costing (watchdog stops it after $WATCHDOG_MIN min without a full run)"; else echo "$(date '+%F %T') copy confirmed; the machine terminates itself"; fi
    exit 0
  fi
  sleep 20
done
echo "Copy not confirmed or papers missing (L $(nok L)/$EXP_L, S $(nok S)/$EXP_S); the machine will only stop after 60 minutes. Check it in the RunPod website."
