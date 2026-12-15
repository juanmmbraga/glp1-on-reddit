#!/bin/bash
# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/pod_setup.sh. Copied for the public repository on 15 Dec 2026; not run again after copying.
# pod side: installs Ollama 0.40.3 and pulls the model(s) (args). Idempotent.
DIR=/workspace/open30; mkdir -p $DIR/logs; cd $DIR
event() { echo "$(date '+%F %T') $*" | tee -a logs/events.log; }
event "setup started"
apt-get update -qq && apt-get install -y -qq zstd rsync >/dev/null 2>&1
ollama -v 2>/dev/null | grep -q 0.40.3 || curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.3 sh >>logs/install.log 2>&1
export OLLAMA_MODELS=/workspace/ollama_models OLLAMA_NOPRUNE=1
pgrep -x ollama >/dev/null || { OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >>logs/ollama.log 2>&1 & }
until curl -s http://127.0.0.1:11434 >/dev/null; do sleep 1; done
for M in "$@"; do OLLAMA_HOST=127.0.0.1:11434 ollama pull $M >>logs/pull.log 2>&1 || { event "ERROR: download of $M failed"; exit 1; }; done
event "models downloaded"; ollama -v >>logs/events.log 2>&1
