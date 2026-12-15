#!/bin/bash
# Name in the author's project: RQ1 - Literature review/8_checks/recheck_on_mac.sh. Copied for the public repository on 15 Dec 2026; not run again after copying.
# recheck_on_mac.sh - overnight: both screening models answer the 150 papers of the model-choice
# test again on this Mac, with the same code, prompts, settings and model builds as on the rented
# card, then 8_checks/recheck_on_another_machine.py compares the decisions.
#
#   bash "8_checks/recheck_on_mac.sh" [SSD]        (from the project folder; SSD default /Volumes/Reddit)
#
# - Answers go to ~/glp1_local/recheck_mac/ only; the screening's answers are never touched.
# - The script starts its own Ollama server (port 11435), one model at a time, with the server
#   settings of the rented cards (flash attention on, 16,384-token context, one paper at a time),
#   and stops it afterwards. The Ollama app may stay open; its loaded models are unloaded first.
# - Gemma: the screening's build (6114515d63c1, about 8 GB) is downloaded once into a model store
#   on the SSD (SSD/ollama_models). The Mac's own models, including the earlier gemma4:12b build used
#   in the full-text step, are not changed.
# - gpt-oss:20b is read from the Mac's own store, which already holds the screening's build
#   (f38aa0c53da5); if the server reports another build, the screening's build is downloaded into
#   the SSD store instead (about 14 GB).
# - The run stops if a model is not exactly the screening's build. Stopped runs resume: run the same
#   command again.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=~/.venvs/glp1_review_pipeline/bin/python
OUT=~/glp1_local/recheck_mac
SSD="${1:-/Volumes/Reddit}"
STORE="${STORE:-$SSD/ollama_models}"   # 15 Nov: STORE=/Volumes/Reddit/ollama_models_6114 holds the screening Gemma build exactly (registry manifest + files by sha256)
PORT=11435
API="http://127.0.0.1:$PORT"
GEMMA_BUILD=${GEMMA_BUILD:-6114515d63c1}   # 15 Nov: the registry now serves c7597fc90b86; run with GEMMA_BUILD=c7597fc90b86 to accept it (reported as a different build)
GPTOSS_BUILD=f38aa0c53da5
MACHINE=macbook_air_m4
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

digest() {   # first 12 characters of a model's build on our server, or nothing if absent
  curl -s "$API/api/tags" | python3 -c "import json,sys
m=[x for x in json.load(sys.stdin).get('models',[]) if x['name']=='$1']
print(m[0]['digest'][:12] if m else '')"
}
start_server() {   # $1: the model store to read
  OLLAMA_MODELS="$1" OLLAMA_HOST="127.0.0.1:$PORT" OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=16384 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NOPRUNE=1 \
    ollama serve >> "$OUT/server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 60); do curl -s "$API/api/version" > /dev/null && return 0; sleep 1; done
  echo "our Ollama server did not start (see $OUT/server.log)"; exit 1
}
stop_server() { if [ -n "${SERVER:-}" ]; then kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; SERVER=; fi; }
trap stop_server EXIT
unload_app_models() {   # free the memory held by the Ollama app's server, if it is running
  curl -s http://127.0.0.1:11434/api/ps 2>/dev/null | python3 -c "import json,sys
try: print('\n'.join(m['name'] for m in json.load(sys.stdin).get('models',[])))
except Exception: pass" | while read -r m; do
    [ -n "$m" ] && curl -s http://127.0.0.1:11434/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" > /dev/null && echo "unloaded $m from the Ollama app"
  done
}
pull_into_ssd() {   # $1: model; downloads into the SSD store (our server must be reading it)
  FREE=$(df -g "$SSD" | tail -1 | awk '{print $4}')
  [ "$FREE" -ge 20 ] || { echo "Only $FREE GB free on $SSD: stopping."; exit 1; }
  echo "downloading $1 into $STORE ..."
  OLLAMA_HOST="127.0.0.1:$PORT" ollama pull "$1" || { echo "download of $1 failed"; exit 1; }
}

echo "=== recheck on this Mac, started $(date '+%Y-%m-%d %H:%M')"
[ -d "$SSD" ] || { echo "$SSD is not mounted: plug in the SSD (or give its path) and run again."; exit 1; }
mkdir -p "$STORE"
caffeinate -i -w $$ &                                   # keep the Mac awake while this runs
unload_app_models

# 1. Gemma 4 12B, from the SSD store
start_server "$STORE"
echo "our server: Ollama $(curl -s "$API/api/version")"
[ "$(digest gemma4:12b)" = "$GEMMA_BUILD" ] || pull_into_ssd gemma4:12b
[ "$(digest gemma4:12b)" = "$GEMMA_BUILD" ] || { echo "gemma4:12b is build $(digest gemma4:12b), not $GEMMA_BUILD: stopping."; exit 1; }
echo "gemma4:12b: build $(digest gemma4:12b)"
"$PY" 3_abstract_screening.py --model-choice --model gemma4:12b --recheck "$OUT" --servers "$PORT" --parallel 1 --machine "$MACHINE"
stop_server

# 2. gpt-oss-20b, from the Mac's own store (or the SSD store if the build there differs)
start_server "$HOME/.ollama/models"
if [ "$(digest gpt-oss:20b)" != "$GPTOSS_BUILD" ]; then
  echo "the Mac's gpt-oss:20b is build $(digest gpt-oss:20b), not $GPTOSS_BUILD: using the SSD store"
  stop_server; start_server "$STORE"
  [ "$(digest gpt-oss:20b)" = "$GPTOSS_BUILD" ] || pull_into_ssd gpt-oss:20b
fi
[ "$(digest gpt-oss:20b)" = "$GPTOSS_BUILD" ] || { echo "gpt-oss:20b is build $(digest gpt-oss:20b), not $GPTOSS_BUILD: stopping."; exit 1; }
echo "gpt-oss:20b: build $(digest gpt-oss:20b)"
"$PY" 3_abstract_screening.py --model-choice --model gpt-oss:20b --think low --recheck "$OUT" --servers "$PORT" --parallel 1 --machine "$MACHINE"
stop_server

"$PY" 8_checks/recheck_on_another_machine.py \
  "$HOME/glp1_local/recheck_pod/2026-11-15_194-68-245-56=another machine with the same kind of card (RTX A6000)" \
  "$HOME/glp1_local/recheck_pod/2026-11-15_194-68-245-237=a different kind of card (NVIDIA A40)" \
  "$OUT=the author's computer (MacBook Air M4)"
echo "=== finished $(date '+%Y-%m-%d %H:%M'); results: 8_checks/recheck_on_another_machine.md"
