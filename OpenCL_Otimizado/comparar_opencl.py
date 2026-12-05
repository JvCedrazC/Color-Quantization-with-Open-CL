#!/usr/bin/env python3
"""Validacao pequena e exata das duas implementacoes e do serial fornecido."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAIVE = ROOT / "OpenCL/octree_naive"
OPT = HERE / "octree_otimizada"
SERIAL = HERE / "versoes/octree_serial"
ORIGINAL = HERE / "versoes/serial_original.c"


def run(cmd, log):
    result = subprocess.run([str(x) for x in cmd], text=True, capture_output=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode == 77:
        return None
    if result.returncode:
        raise RuntimeError(f"Falhou: {cmd}; veja {log}")
    return result.stdout


def fixtures(path):
    rng = random.Random(508)
    cases = {
        "uniforme": (1, 1, bytes([120, 80, 40])),
        "aleatoria": (137, 71, bytes(rng.randrange(256) for _ in range(137*71*3))),
        "empates": (257, 1, bytes([v for i in range(257) for v in ((i*71)%256, (i*33)%256, (i*17)%256)])),
        "binario_espaco": (5, 1, bytes([10, 13, 32, 9, 0, 255, 1, 2, 3, 255, 0, 4, 70, 70, 70])),
    }
    for name, (w, h, data) in cases.items():
        f = path / (name+".ppm")
        f.write_bytes(f"P6\n# teste deterministico\n{w} {h}\n255\n".encode()+data)
        yield name, f


def tests(out):
    with tempfile.TemporaryDirectory(prefix="octree-validacao-") as tmp:
        tmp = Path(tmp)
        orig = tmp / "original"
        run(["gcc", "-std=gnu11", "-O2", ORIGINAL, "-lm", "-o", orig], out/"compilacao_original.log")
        checked = 0
        for name, image in fixtures(tmp):
            for colors in (1, 4, 16):
                ref = tmp/"ref.ppm"
                run([SERIAL, image, colors, ref], out/f"serial_{name}_{colors}.log")
                # O original consome bytes iniciais de whitespace no raster.
                # O teste especial valida essa correcao no parser compartilhado.
                if name != "binario_espaco":
                    run([orig, image, colors, tmp/"original.ppm"], out/f"original_{name}_{colors}.log")
                    assert ref.read_bytes() == (tmp/"original.ppm").read_bytes(), (name, colors, "original")
                for label, exe in (("naive",NAIVE),("otimizada",OPT)):
                    for local in (32,64,128,256,512):
                        dst = tmp/"gpu.ppm"
                        text = run([exe,image,colors,dst,local,1], out/f"{label}_{name}_{colors}_{local}.log")
                        if text is None:
                            continue
                        assert ref.read_bytes() == dst.read_bytes(), (name,colors,label,local)
                        checked += 1
        invalid = tmp/"invalida.ppm"
        invalid.write_bytes(b"P6\n4 4\n255\n123")
        for exe in (NAIVE, OPT, SERIAL):
            r = subprocess.run([str(exe),str(invalid),"4",str(tmp/"bad.ppm")],capture_output=True)
            assert r.returncode != 0
    (out/"validacao.json").write_text(json.dumps({"comparacoes_exatas":checked, "original":str(ORIGINAL),
        "casos":["uniforme","aleatoria","empates","binario_espaco"],"paletas":[1,4,16],
        "locais":[32,64,128,256,512],"resultado":"OK"}, indent=2))
    print(f"VALIDACAO: {checked} comparacoes exatas OK", flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test-only",action="store_true")
    a=p.parse_args()
    out=HERE/"resultados"/("testes_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    tests(out)
    print(out,flush=True)

if __name__ == "__main__":
    main()
