#!/usr/bin/env python3
"""Regenera OpenCL/Readme.md a partir dos CSVs, sem repetir benchmarks."""
import csv
import json
from pathlib import Path
import sys
from executar_ciclos import report

if len(sys.argv)!=2:
    raise SystemExit("Uso: python3 atualizar_relatorio.py resultados/ciclos_...")
out=Path(sys.argv[1]).resolve()
meta=json.loads((out/"metadados.json").read_text())
rows=list(csv.DictReader((out/"amostras.csv").open()))
for r in rows:
    for key in ("local","cycle","local_bytes"): r[key]=int(r[key])
    for key in ("kernel_ns","h2d_s","d2h_s","gpu_wall_s","total_s","cpu_s","process_wall_s"): r[key]=float(r[key])
cycles=meta["cycles"]
complete=all(len({(r["cycle"],r["image"]) for r in rows if r["version"]==v})==cycles*10
             for v in ("serial","naive","otimizada"))
report(out,[Path(x) for x in meta["images"]],rows,cycles,Path(meta["output"]),complete)
print("OpenCL/Readme.md atualizado a partir de",out)
