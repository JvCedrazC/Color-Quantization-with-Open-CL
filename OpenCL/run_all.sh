#!/usr/bin/env bash
# Compila, valida o serial original, mede e atualiza OpenCL/Readme.md.
# bash OpenCL/run_all.sh [diretorio_das_10_imagens] [ciclos=3] [saida.ppm]
main() {
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [ "${1:-}" = "--report-only" ]; then
    python3 "$TASK_ROOT/OpenCL_Otimizado/atualizar_relatorio.py" "${2:?Informe a pasta da rodada}"
    exit 0
fi
INPUT_DIR="${1:-$SCRIPT_DIR/imagens_envio}"
CYCLES="${2:-3}"
OUTPUT="${3:-/dev/shm/octree_saida.ppm}"
ENV_DIR="$SCRIPT_DIR/resultados/ambiente"
mkdir -p "$ENV_DIR"
make -C "$TASK_ROOT/OpenCL_Otimizado" all 2>&1 | tee "$ENV_DIR/compilacao.log"
lscpu > "$ENV_DIR/lscpu.txt"
date --iso-8601=seconds > "$ENV_DIR/data.txt"
if command -v clinfo >/dev/null; then clinfo > "$ENV_DIR/clinfo.txt" 2>&1; fi
MONITOR_PID=""
stop_monitor() {
    if [ -n "$MONITOR_PID" ]; then kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true; fi
}
trap stop_monitor EXIT
if command -v nvidia-smi >/dev/null; then
    nvidia-smi > "$ENV_DIR/nvidia-smi.txt"
    nvidia-smi dmon -s pucvmet -d 1 > "$ENV_DIR/nvidia-smi-dmon.txt" 2>&1 &
    MONITOR_PID=$!
fi
python3 "$TASK_ROOT/OpenCL_Otimizado/executar_ciclos.py" "$INPUT_DIR" "$CYCLES" "$OUTPUT"
echo "Concluido. Relatorio: $SCRIPT_DIR/Readme.md"
exit 0
}
main "$@"
