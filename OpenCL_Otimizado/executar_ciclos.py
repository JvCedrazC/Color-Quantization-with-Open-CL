#!/usr/bin/env python3
"""Cada amostra e um ciclo ORDENADO de dez imagens, nao uma imagem."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import statistics
import subprocess
import time
import shutil
from comparar_opencl import tests, NAIVE, OPT, SERIAL, HERE


def command(cmd, log, timefile):
    result=subprocess.run(["/usr/bin/time","-v","-o",str(timefile)]+[str(x) for x in cmd],
                          text=True,capture_output=True)
    log.write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(f"Falha ({result.returncode}): veja {log}")
    return result.stdout


def mean_sd(values):
    return f"{statistics.mean(values):.6f} ± {statistics.stdev(values):.6f}" if len(values)>1 else f"{values[0]:.6f} (parcial)"


def external_metrics(path):
    import re
    text=path.read_text()
    def val(label):
        match=re.search(re.escape(label)+r": ([0-9.]+)",text)
        return float(match.group(1)) if match else 0.0
    m=re.search(r"Elapsed .*?: ([0-9:.]+)",text)
    elapsed=0.0
    if m:
        for part in m.group(1).split(":"): elapsed=60*elapsed+float(part)
    return elapsed,val("User time (seconds)"),val("System time (seconds)"),val("Maximum resident set size (kbytes)")


def report(out, images, rows, cycles, output, complete=False):
    root=HERE.parent
    serial_cycles={c:sum(r["total_s"] for r in rows if r["version"]=="serial" and r["cycle"]==c)
                   for c in range(1,cycles+1)
                   if sum(r["version"]=="serial" and r["cycle"]==c for r in rows)==10}
    table=[]
    serial_mean=statistics.mean(serial_cycles.values()) if serial_cycles else None
    if serial_cycles: table.append(f"| C serial | — | {len(serial_cycles)} | {mean_sd(list(serial_cycles.values()))} | — | — | 1,000 |")
    summaries=[dict(cycle=c,version="serial",local=0,total_s=t,kernel_s=0,
                    h2d_s=0,d2h_s=0,cpu_s=t) for c,t in serial_cycles.items()]
    for v in ("naive","otimizada"):
        for local in (32,64,128,256,512):
            samples=[]
            for cycle in range(1,cycles+1):
                batch=[r for r in rows if r["version"]==v and r["local"]==local and r["cycle"]==cycle]
                if len(batch)!=10: continue
                samples.append(dict(cycle=cycle,version=v,local=local,total_s=sum(r["total_s"] for r in batch),
                                    kernel_s=sum(r["kernel_ns"] for r in batch)/1e9,
                                    h2d_s=sum(r["h2d_s"] for r in batch),d2h_s=sum(r["d2h_s"] for r in batch),
                                    cpu_s=sum(r["cpu_s"] for r in batch)))
            summaries.extend(samples)
            if not samples:
                table.append(f"| {v} | {local} | 0 | não medido / limite do kernel | — | — | — |")
                continue
            totals=[s["total_s"] for s in samples]; kn=[s["kernel_s"]*1e9 for s in samples]
            payload=sum((r.stat().st_size-19)*2 for r in images)/statistics.mean(kn)
            speed=serial_mean/statistics.mean(totals) if serial_mean else 0
            table.append(f"| {v} | {local} | {len(samples)} | {mean_sd(totals)} | {mean_sd(kn)} | {payload:.3f} | {speed:.4f} |")
    if summaries:
        with (out/"ciclos.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    external_table=[]
    cost_table=[]
    for v in ("serial","naive","otimizada"):
        for c in range(1,cycles+1):
            files=sorted(out.glob(f"{v}_c{c}_*.time"))
            finished={r["image"] for r in rows if r["version"]==v and r["cycle"]==c}
            if len(files)==10 and len(finished)==10:
                values=[external_metrics(f) for f in files]
                external_table.append(f"| {v} | {c} | {sum(x[0] for x in values):.3f} | {sum(x[1] for x in values):.3f} | {sum(x[2] for x in values):.3f} | {max(x[3] for x in values):.0f} |")
    for v in ("naive","otimizada"):
        batch=[s for s in summaries if s["version"]==v and s["local"]==256]
        if batch:
            avg=lambda key:statistics.mean(s[key] for s in batch)
            su=serial_mean/avg("kernel_s") if serial_mean else 0
            cost_table.append(f"| {v} | {avg('cpu_s'):.6f} | {avg('h2d_s'):.6f} | {avg('kernel_s'):.6f} | {avg('d2h_s'):.6f} | {avg('total_s')-avg('kernel_s'):.6f} | {su:.3f} |")
    conclusions=[]
    for v in ("naive","otimizada"):
        candidates=[l for l in (32,64,128,256,512) if any(s["version"]==v and s["local"]==l for s in summaries)]
        if candidates and serial_mean:
            avg=lambda l,key:statistics.mean(s[key] for s in summaries if s["version"]==v and s["local"]==l)
            best=min(candidates,key=lambda l:avg(l,"total_s"))
            conclusions.append(f"- **{v}**: menor total no local **{best}**, {avg(best,'total_s'):.3f} s/ciclo; speedup total **{serial_mean/avg(best,'total_s'):.3f}×**.")
    if any(s["version"]=="naive" and s["local"]==256 for s in summaries) and any(s["version"]=="otimizada" and s["local"]==256 for s in summaries):
        avg=lambda v,key:statistics.mean(s[key] for s in summaries if s["version"]==v and s["local"]==256)
        ratio=avg("naive","kernel_s")/avg("otimizada","kernel_s")
        conclusions.append(f"- Em local 256, a razão entre kernel naive e otimizado foi **{ratio:.3f}×**; {'a otimizada reduziu o tempo do kernel' if ratio>1 else 'a otimizada não reduziu o tempo do kernel'}.")
    resource_table=[]
    for v in ("naive","otimizada"):
        vals={r["local_bytes"] for r in rows if r["version"]==v}
        if vals: resource_table.append(f"| {v} | {', '.join(str(x) for x in sorted(vals))} |")
    batch_serial=sum(serial_cycles.values())
    gpu_log=next(iter(sorted(out.glob("otimizada_*.log"))),None)
    info=gpu_log.read_text() if gpu_log else ""
    device=next((l.split(": ",1)[1] for l in info.splitlines() if l.startswith("DEVICE:")),"a medir")
    rel="../OpenCL_Otimizado/resultados/"+out.name
    text=f"""# Trabalho 4 — Octree serial, OpenCL naive e OpenCL otimizada

Disciplina: TEC508/PGCC011 — Computação de Alto Desempenho.

## Execução e critério de comparação

**Estado: {'CONCLUÍDO' if complete else 'EM EXECUÇÃO — resultados parciais'}.**

Cada repetição é **um ciclo completo de dez imagens**, nesta ordem:
`potm2608.ppm`, `potm2608a.ppm`, `potm2608b.ppm`,
`potm2608c.ppm`, `potm2608d.ppm`, `potm2608e.ppm`,
`potm2608f.ppm`, `potm2608g.ppm`, `potm2608h.ppm`,
`potm2608i.ppm`. Serão executados **{cycles} ciclos por versão**.
Média e desvio são calculados sobre os totais desses ciclos, não sobre
imagens individuais. A baseline C serial e as duas versões recebem a mesma
sequência, paleta de quatro cores e número de ciclos.

```bash
# A partir da raiz do projeto:
bash OpenCL/run_all.sh OpenCL/imagens_envio 3 /dev/shm/octree_saida.ppm
# Ou, dentro de OpenCL:
bash run_all.sh imagens_envio 3 /dev/shm/octree_saida.ppm
# A entrada pode ser outro diretório que contenha as mesmas dez imagens.
```

Argumentos: diretório de entrada, número de ciclos (mínimo 3) e arquivo de
saída. O mesmo PPM de saída é **sobrescrito**, nunca é criada uma saída por
entrada. O padrão usa `/dev/shm` por haver menos de 500 MB livres no disco;
para uma saída persistente, informe um arquivo em volume com espaço suficiente.
As imagens originais são preservadas. O script aceita nomes absolutos ou
relativos, registra `clinfo`, `lscpu`, `nvidia-smi` e `nvidia-smi dmon`,
compila, valida e atualiza este README.

Requisitos: Linux, GCC, make, Python 3, headers e loader OpenCL, runtime OpenCL
da GPU e `/usr/bin/time`. `clinfo` e `nvidia-smi` são coletados quando
disponíveis. Nenhum pacote Python externo é necessário.

## Código de origem e equivalência

A referência é [serial_original.c](../OpenCL_Otimizado/versoes/serial_original.c),
utilizado como referência serial, sem dithering (`color_quant(im,c,0)`).
As operações do heap, o desempate e a ordem de inserção foram mantidos.
O parser P6 foi corrigido para não consumir bytes RGB que equivalem a espaços;
o pool é reinicializado corretamente. O original não foi alterado.

| Versão | Fonte host | Kernel |
|---|---|---|
| C serial | [serial.c](../OpenCL_Otimizado/versoes/serial.c) | nenhum |
| OpenCL naive | [octree_naive.c](octree_naive.c) | [naive.cl](naive.cl) |
| OpenCL otimizada | [octree_otimizada.c](../OpenCL_Otimizado/octree_otimizada.c) | [otimizada.cl](../OpenCL_Otimizado/otimizada.cl) |

As duas versões são **híbridas**: construção e redução da paleta ficam na CPU;
o percurso da octree e substituição de cada pixel executam na GPU com OpenCL.
Não se afirma que a construção da árvore foi paralelizada. Isso preserva
exatamente o comportamento do serial, cujo desempate depende da ordem dos pixels.
As antigas variantes de histograma não fazem parte desta comparação.

O código CPU comum está em `../OpenCL_Otimizado/versoes/octree_base.h`;
o host comum em `host.h`. Para subir o trabalho, mantenha as duas pastas.
Compilação: GCC `-std=c11 -O2 -g -Wall -Wextra`, `-lOpenCL -lm` nas versões GPU.

## Otimizações

| Aspecto | Naive | Otimizada |
|---|---|---|
| Work-item | Um pixel | Um pixel |
| Tabela de filhos e cores | `__global` | Fonte `__constant`, carga cooperativa em `__local` |
| Reuso da tabela | Consultas globais | Tabela compartilhada por todos os pixels do work-group |
| RGB | Acessos escalares | `vload3` / `vstore3` em pixels contíguos |
| Sincronização | Sem barreira | Barreira após carga da tabela |
| Percurso | `break` no filho ausente | Mesmo critério de parada |

Os itens de padding só retornam depois da barreira. A divergência do percurso
é mantida, pois trajetórias têm tamanhos distintos e a versão fixa anteriormente
testada não demonstrou vantagem. `vload3` é uma operação vetorial OpenCL e não
garante, isoladamente, uma única transação de hardware.

## Ambiente e corretude

GPU: **{device}**. CPU, versão do driver, limites de work-items, compute units,
memória local/constante e monitoramento estão nos [logs de ambiente]({rel}/ambiente/).
As dez imagens originais têm 14.416 × 11.473 pixels cada
(165.394.768 pixels e 496.184.304 bytes RGB).

Os testes pequenos abrangem imagem uniforme, aleatória, empates de heap,
raster começando com whitespace, paletas 1/4/16, locais 32/64/128/256/512 e
entradas truncadas. Cada configuração suportada compara PPMs byte a byte; a
referência derivada também é comparada ao executável do serial enviado nos
casos que não acionam o defeito do parser original. Na carga real, toda saída
GPU é comparada com o mapeamento CPU da mesma octree antes da gravação.
Ver [validação]({rel}/validacao.json).

## Resultados por ciclo completo de dez imagens

Os valores são **média ± desvio padrão amostral** entre ciclos completos.

| Versão | Local | Ciclos completos | Total modelado por ciclo (s) | Kernel por ciclo (ns) | Payload RGB (GB/s) | Speedup total vs C |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

Tempo interno acumulado da baseline em ciclos completos: **{batch_serial:.3f} s**.
Os 200 s são ultrapassados no acumulado dos {cycles} ciclos de dez imagens,
não em cada imagem nem necessariamente em um único ciclo.
Não foram fabricados resultados para ciclos ou locais ainda não executados.

### Leitura dos resultados

{chr(10).join(conclusions)}

A cópia da tabela para memória local tem custo por work-group; com apenas
quatro nós, caches da memória global também podem servir a naive eficientemente.
Por isso a otimização deve ser julgada pelo resultado medido, e uma melhora
no kernel não implica o mesmo ganho no total dominado pela construção CPU.

As duas versões usam a mesma rotina de construção CPU. Diferenças de tempo
nessa fase não são evidência de ganho das otimizações GPU. Os totais devem ser
lidos junto à decomposição dos custos: atribuir uma melhora exclusivamente
à memória local exige isolar o efeito no kernel e considerar a dispersão
entre ciclos e as condições de execução.

## Como os tempos são medidos

Cada evento OpenCL mede `CL_PROFILING_COMMAND_END - START`.
H2D inclui pixels e tabelas; D2H inclui a imagem RGB completa.
A fila usa `CL_QUEUE_PROFILING_ENABLE` e o host usa
`clock_gettime(CLOCK_MONOTONIC)`. Cada retorno OpenCL é verificado com
`CHECK_CL`. O NDRange é arredondado para múltiplo do local size.

Para a varredura, cada imagem constrói a paleta CPU uma vez por versão e
executa uma fase GPU para cada local. O total **modelado** de uma imagem em
cada configuração é `CPU_paleta + setup_da_configuração + fase_GPU_wall`.
O total modelado de ciclo soma as dez imagens. Essa reutilização entre os
locais reduz o custo da coleta; a CPU é adicionada ao total de cada local
para permitir comparação com a quantização serial inteira. Setup inclui
contexto, fila, compilação e buffers. Validação e I/O ficam fora dos totais
internos. O desvio entre ciclos inclui novas construções CPU e novos processos.

A ordem dos locais é fixa, 32 → 64 → 128 → 256 → 512. A primeira configuração
pode pagar first-touch dos buffers e aquecimento do driver, enquanto as
seguintes reutilizam páginas já tocadas. Por isso, o ranking entre locais
é indicativo e não isola causalmente o efeito do tamanho do grupo.

Os arquivos `.time` guardam `/usr/bin/time -v`: wall, user, system e Maximum RSS
de cada processo. O processo OpenCL abrange a varredura de locais, validações
e gravação do mesmo PPM; seu wall externo não equivale ao total modelado de
um único local. Não se soma RSS entre imagens sequenciais como pico de memória.

### Custos por ciclo, local 256

| Versão | Paleta CPU (s) | H2D (s) | Kernel (s) | D2H (s) | Total menos kernel (s) | Speedup kernel |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cost_table)}

### Medição externa dos ciclos

| Versão | Ciclo | Wall dos processos (s) | User (s) | System (s) | Máximo RSS sequencial (KiB) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(external_table)}

O wall externo das versões GPU inclui a varredura de locais. Não é o tempo
de uma única configuração nem substitui o total modelado acima.

### Memória local reportada por work-group

| Versão | Bytes (`CL_KERNEL_LOCAL_MEM_SIZE`) |
|---|---:|
{chr(10).join(resource_table)}

O valor reportado pelo driver pode incluir alinhamento e memória interna,
além do tamanho explícito dos argumentos `__local`.

## Métricas e limitações

- Bandwidth de payload: `6 × soma(N) / soma(T_kernel)`. O tráfego de tabelas e
  efeitos de cache não estão incluídos; não é uma medida de tráfego físico.
- Speedup total: `média(T_serial_ciclo) / média(T_OpenCL_ciclo)`.
  Speedup kernel, disponível nos CSVs a partir do tempo serial e do kernel,
  compara a quantização inteira com apenas a substituição GPU e deve ser lido
  como limite parcial, não aceleração fim a fim.
- O kernel usa aritmética inteira: GFLOPS FP32 é 0. O pico FP32 de 16,3 TFLOPS e
  bandwidth de 672 GB/s são da TITAN RTX, não da RTX 3050 usada nesta máquina.
- Ocupação real exige registradores por thread e limites de residência por SM.
  OpenCL portátil não expõe todos esses dados; memória privada não equivale a
  registradores. São coletados memória local, privada e limite do kernel, mas
  não é apresentado um percentual de ocupação sem fundamento.
- O driver limitou `CL_KERNEL_WORK_GROUP_SIZE` a 256 nesta instalação.
  Local 512 é tentado e registrado como indisponível se esse limite persistir.
- O `dmon` coleta a cada segundo e pode perder picos de kernels de poucos
  milissegundos. Os eventos OpenCL são a referência primária de tempo.
- Construção e fold CPU continuam sendo o limite de aceleração por Amdahl.
  Uma otimização de memória no mapeamento pode não acelerar o programa completo.
- Comparação controlada com OpenMP/4 threads, MPI/4 processos e crossover por
  tamanho ainda não foi medida; tempos de trabalhos anteriores não foram
  misturados com esta rodada.

## Evidências e organização

- [Amostras por imagem]({rel}/amostras.csv).
- [Totais por ciclo]({rel}/ciclos.csv).
- [Pasta com todos os logs e time -v]({rel}/).
- [Metadados e ordem de entrada]({rel}/metadados.json).
- As imagens e os binários são ignorados pelo Git; fontes, scripts e logs de
  medição são pequenos e podem ser enviados ao repositório.
"""
    target=root/"OpenCL/Readme.md"
    pending=target.with_suffix(".md.tmp")
    pending.write_text(text)
    pending.replace(target)
    with (out/"amostras.csv").open("w") as f:
        fields=["version","local","cycle","image","kernel_ns","h2d_s","d2h_s","gpu_wall_s","total_s","cpu_s","local_bytes","process_wall_s"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path);p.add_argument("cycles",type=int)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.cycles<3: p.error("use pelo menos 3 ciclos completos")
    images=[a.directory/("potm2608"+suffix+".ppm") for suffix in [""]+list("abcdefghi")]
    for f in images:
        if not f.is_file(): p.error(f"Imagem obrigatoria ausente: {f}")
    if a.output.resolve() in [f.resolve() for f in images]: p.error("Saida nao pode sobrescrever entrada")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=HERE/"resultados"/("ciclos_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    env=HERE.parent/"OpenCL/resultados/ambiente"
    if env.exists(): shutil.copytree(env,out/"ambiente",dirs_exist_ok=True)
    (out/"metadados.json").write_text(json.dumps({"images":[str(i.resolve()) for i in images],"cycles":a.cycles,"output":str(a.output.resolve())},indent=2))
    tests(out)
    rows=[]
    report(out,images,rows,a.cycles,a.output)
    for cycle in range(1,a.cycles+1):
        for v,exe in (("serial",SERIAL),("naive",NAIVE),("otimizada",OPT)):
            for image in images:
                print(f"CICLO {cycle}/{a.cycles} | {v} | {image.name}",flush=True)
                prefix=f"{v}_c{cycle}_{image.stem}"
                args=[exe,image,4,a.output]
                if v!="serial": args+=["all",1]
                start=time.monotonic()
                text=command(args,out/(prefix+".log"),out/(prefix+".time"))
                wall=time.monotonic()-start
                if v=="serial":
                    t=float(next(l.split(":")[1] for l in text.splitlines() if l.startswith("SERIAL_S:")))
                    rows.append(dict(version=v,local=0,cycle=cycle,image=image.name,kernel_ns=0,h2d_s=0,d2h_s=0,gpu_wall_s=0,total_s=t,cpu_s=t,local_bytes=0,process_wall_s=wall))
                else:
                    for line in text.splitlines():
                        if not line.startswith("SAMPLE,"): continue
                        _,_,l,r,kn,h,d,gpu,total,cpu,bw,lmem=line.split(",")
                        rows.append(dict(version=v,local=int(l),cycle=cycle,image=image.name,kernel_ns=float(kn),h2d_s=float(h),d2h_s=float(d),gpu_wall_s=float(gpu),total_s=float(total),cpu_s=float(cpu),local_bytes=int(lmem),process_wall_s=wall))
                report(out,images,rows,a.cycles,a.output)
    report(out,images,rows,a.cycles,a.output,True)
    print(f"CONCLUIDO: {out}",flush=True)

if __name__=="__main__":
    main()
