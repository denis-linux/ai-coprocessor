#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v python3 >/dev/null
python3 benchmark.py --self-test
if ! command -v ollama >/dev/null; then
  echo "Installing Ollama using official installer"
  curl -fsSL https://ollama.com/install.sh -o /tmp/ai-coprocessor-ollama-install.sh
  sh /tmp/ai-coprocessor-ollama-install.sh
fi
export OLLAMA_HOST=127.0.0.1:11434
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; then
  ollama serve > ollama.log 2>&1 &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true' EXIT
  for i in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi
    sleep 1
  done
fi
curl -fsS http://127.0.0.1:11434/api/tags >/dev/null
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
python3 benchmark.py "$@"
