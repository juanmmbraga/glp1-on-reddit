#!/bin/bash
# Name in the author's project: RQ1 - Literature review/3_abstract_screening_on_rented_gpu.sh. Copied for the public repository on 15 Dec 2026; not run again after copying.
# 3_abstract_screening_on_rented_gpu.sh - run 3_abstract_screening.py on a rented graphics card (RunPod), from this Mac.
#
# Uploads 3_abstract_screening.py, 3_abstract_screening.yaml, the research papers (2_clean_and_filter/) and the answers the
# model already has (so only what's missing is screened); installs Ollama 0.40.3 and the model on
# the machine; starts the screening there (copies of the model and CPU threads fitted to the
# machine); copies the new answers back to this Mac every minute; and when the screening ends,
# checks that the Mac's copy is identical to the machine's, then terminates the machine (it
# deletes itself, so it stops costing). Without that confirmation, within 60 minutes, the
# machine only stops. Run it in the background or a terminal you leave open; it can be started
# again with the same command (finished papers are skipped).
#
# Usage:  bash 3_abstract_screening_on_rented_gpu.sh HOST PORT MODEL [more options for 3_abstract_screening.py]
#   bash 3_abstract_screening_on_rented_gpu.sh <rented machine address> 22060 gemma4:12b
#   bash 3_abstract_screening_on_rented_gpu.sh <rented machine address> 22060 gpt-oss:20b --think low --share 1/2
# Several steps on one machine: KEEP_POD=1 keeps it running after a step (it is neither stopped
# nor deleted), so the next step skips the setup; the last step, without KEEP_POD, deletes it.
#   KEEP_POD=1 bash 3_abstract_screening_on_rented_gpu.sh HOST PORT gemma4:12b --model-choice
#   KEEP_POD=1 bash 3_abstract_screening_on_rented_gpu.sh HOST PORT gpt-oss:20b --think low --model-choice
#   bash 3_abstract_screening_on_rented_gpu.sh HOST PORT gemma4:12b
# Each step has its own run file and markers on the machine (named after the model and options).
# A machine kept with KEEP_POD=1 keeps costing until a last step deletes it: delete it in the
# RunPod console if you stop there.
# The machine is named after its address and the date in each answer (--machine).
#
# Lessons from the runs of October 2026: a 48 GB card (RTX A6000) with 7+ CPUs runs two copies;
# 30 GB of disk holds Ollama and two models; some machines reach ollama.com at under 1 MB/s
# (then copy /usr/local/bin/ollama and /usr/local/lib/ollama from another machine).
set -uo pipefail
HOST=$1; PORT=$2; MODEL=$3; shift 3; EXTRA="$*"
cd "$(dirname "$0")"
KEY="$HOME/.ssh/id_ed25519"
DIR=/workspace/review
MACHINE="$(date +%F)_${HOST//./-}"
FILE=$(echo "$MODEL" | tr ':/' '__')
STEP=$(echo "$MODEL $EXTRA" | tr -c 'A-Za-z0-9\n' '_' | tr -s '_')    # this step's name on the machine
KEEP_POD=${KEEP_POD:-0}
pod() { ssh -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p "$PORT" -i "$KEY" "root@$HOST" "$@"; }
sync() { rsync -az -e "ssh -p $PORT -i $KEY" "$@"; }

pod "mkdir -p $DIR/2_clean_and_filter $DIR/3_abstract_screening/answers/$FILE $DIR/logs" || { echo "cannot reach the machine"; exit 1; }
sync 3_abstract_screening.py 3_abstract_screening.yaml "root@$HOST:$DIR/"
if [[ " $EXTRA " == *" --model-choice "* ]]; then
  # The model-choice test sends only its 150 test papers (open-source texts). The research papers
  # and the earlier answers stay on the Mac: all four models answer the whole set on the same machine.
  pod "mkdir -p $DIR/3_abstract_screening/choosing_the_models" && sync 3_abstract_screening/choosing_the_models/test_set_texts.csv "root@$HOST:$DIR/3_abstract_screening/choosing_the_models/"
else
  # Only the papers files of the topics the script screens (not the *_removed files, not ethics_and_bias): about 40 MB less to upload.
  sync 2_clean_and_filter/clinical_background_papers.csv 2_clean_and_filter/mental_health_and_addiction_papers.csv \
       2_clean_and_filter/glp1_on_social_media_papers.csv 2_clean_and_filter/platform_research_methods_papers.csv \
       "root@$HOST:$DIR/2_clean_and_filter/"
  [ -d "3_abstract_screening/answers/$FILE" ] && sync "3_abstract_screening/answers/$FILE/" "root@$HOST:$DIR/3_abstract_screening/answers/$FILE/"
fi

pod "cat > $DIR/run_$STEP.sh" <<EOF
#!/bin/bash
cd $DIR
echo \$\$ > logs/run_$STEP.pid
event() { echo "\$(date '+%F %T') \$*" | tee -a logs/events.log; }
event "setup started"
apt-get update -qq && apt-get install -y -qq zstd >/dev/null
ollama -v 2>/dev/null | grep -q 0.40.3 || curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.3 sh
python3 -c "import yaml" 2>/dev/null || pip install -q pyyaml
export OLLAMA_MODELS=/workspace/ollama_models OLLAMA_NOPRUNE=1
OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >>logs/ollama_11434.log 2>&1 &
until curl -s http://127.0.0.1:11434 >/dev/null; do sleep 1; done
OLLAMA_HOST=127.0.0.1:11434 ollama pull $MODEL >>logs/pull.log 2>&1 || { event "ERROR ($STEP): download failed"; exit 1; }
event "$MODEL downloaded: \$(curl -s http://127.0.0.1:11434/api/tags | python3 -c 'import json,sys; print([m["digest"][:12] for m in json.load(sys.stdin)["models"] if m["name"]=="$MODEL"])')"
pgrep -x nvidia-smi >/dev/null || nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 >>logs/gpu.csv 2>&1 &
python3 -u 3_abstract_screening.py --model $MODEL --start-servers auto --machine $MACHINE $EXTRA >>logs/screen.log 2>&1
event "Run ended ($STEP)"
for i in \$(seq 360); do [ -f logs/mac_has_everything_$STEP ] && break; sleep 10; done
if [ "$KEEP_POD" = 1 ] && [ -f logs/mac_has_everything_$STEP ]; then
  event "The Mac confirmed the copy. Keeping the machine for the next step."
  exit 0
fi
export \$(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
if [ -f logs/mac_has_everything_$STEP ]; then
  event "The Mac confirmed the copy. Terminating the machine."
  runpodctl remove pod "\$RUNPOD_POD_ID" >>logs/events.log 2>&1 || runpodctl stop pod "\$RUNPOD_POD_ID"
else
  event "No confirmation from the Mac. Stopping the machine (not deleting it)."
  runpodctl stop pod "\$RUNPOD_POD_ID" >>logs/events.log 2>&1
fi
EOF
# Start run.sh unless it ended or is still running (its own pid file; a pgrep for "run.sh" would
# match this very command line and never start it).
pod "cd $DIR && { grep -qF 'Run ended ($STEP)' logs/events.log 2>/dev/null || { [ -f logs/run_$STEP.pid ] && kill -0 \$(cat logs/run_$STEP.pid) 2>/dev/null; } || (setsid nohup bash run_$STEP.sh >logs/run_$STEP.log 2>&1 </dev/null &); }"
echo "$(date '+%F %T') running on $HOST as $MACHINE"

ANSWERS="3_abstract_screening/answers/$FILE/$MACHINE.jsonl"
copy() {
  sync "root@$HOST:$DIR/$ANSWERS" "$ANSWERS" 2>/dev/null
  sync "root@$HOST:$DIR/3_abstract_screening/answers/$FILE/${MACHINE}_progress.json" "3_abstract_screening/answers/$FILE/" 2>/dev/null
  mkdir -p "3_abstract_screening/runs/$MACHINE"
  sync --exclude 'ollama_*.log' "root@$HOST:$DIR/logs/" "3_abstract_screening/runs/$MACHINE/" 2>/dev/null
  sync "root@$HOST:$DIR/3_abstract_screening/runs.csv" "3_abstract_screening/runs/$MACHINE/runs.csv" 2>/dev/null
}
until pod "grep -qF 'Run ended ($STEP)' $DIR/logs/events.log || grep -qF 'ERROR ($STEP)' $DIR/logs/events.log"; do
  copy; tail -n 1 "3_abstract_screening/runs/$MACHINE/screen.log" 2>/dev/null
  sleep 60
done
for try in 1 2 3 4 5 6 7 8 9 10; do
  copy
  remote=$(pod "sha1sum < $DIR/$ANSWERS 2>/dev/null" | cut -d' ' -f1)
  here=$(shasum < "$ANSWERS" 2>/dev/null | cut -d' ' -f1)
  if [ -z "$remote" ] || [ "$remote" = "$here" ]; then
    pod "touch $DIR/logs/mac_has_everything_$STEP" && if [ "$KEEP_POD" = 1 ]; then echo "$(date '+%F %T') copy confirmed; the machine stays on for the next step (it keeps costing)"; else echo "$(date '+%F %T') copy confirmed; the machine terminates itself"; fi
    echo "Now run: python 3_abstract_screening.py --tables --model $MODEL, then python 3_abstract_decisions.py"
    exit 0
  fi
  sleep 20
done
echo "Copy not confirmed; the machine will only stop after 60 minutes. Check it in the RunPod website."
