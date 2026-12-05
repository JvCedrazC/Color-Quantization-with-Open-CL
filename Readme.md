# Trabalho 4 — Octree serial, OpenCL naive e OpenCL otimizada

Disciplina: TEC508/PGCC011 — Computação de Alto Desempenho.

## Execução e critério de comparação

**Estado: CONCLUÍDO.**

Cada repetição é **um ciclo completo de dez imagens**, nesta ordem:
`potm2608.ppm`, `potm2608a.ppm`, `potm2608b.ppm`,
`potm2608c.ppm`, `potm2608d.ppm`, `potm2608e.ppm`,
`potm2608f.ppm`, `potm2608g.ppm`, `potm2608h.ppm`,
`potm2608i.ppm`. Serão executados **3 ciclos por versão**.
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

GPU: **NVIDIA GeForce RTX 3050 6GB Laptop GPU**. CPU, versão do driver, limites de work-items, compute units,
memória local/constante e monitoramento estão nos [logs de ambiente](../OpenCL_Otimizado/resultados/ciclos_20261205_150150/ambiente/).
As dez imagens originais têm 14.416 × 11.473 pixels cada
(165.394.768 pixels e 496.184.304 bytes RGB).

Os testes pequenos abrangem imagem uniforme, aleatória, empates de heap,
raster começando com whitespace, paletas 1/4/16, locais 32/64/128/256/512 e
entradas truncadas. Cada configuração suportada compara PPMs byte a byte; a
referência derivada também é comparada ao executável do serial enviado nos
casos que não acionam o defeito do parser original. Na carga real, toda saída
GPU é comparada com o mapeamento CPU da mesma octree antes da gravação.
Ver [validação](../OpenCL_Otimizado/resultados/ciclos_20261205_150150/validacao.json).

## Resultados por ciclo completo de dez imagens

Os valores são **média ± desvio padrão amostral** entre ciclos completos.

| Versão | Local | Ciclos completos | Total modelado por ciclo (s) | Kernel por ciclo (ns) | Payload RGB (GB/s) | Speedup total vs C |
|---|---:|---:|---:|---:|---:|---:|
| C serial | — | 3 | 186.838141 ± 2.259370 | — | — | 1,000 |
| naive | 32 | 3 | 172.476891 ± 6.173492 | 164374197.333333 ± 439571.653997 | 60.373 | 1.0833 |
| naive | 64 | 3 | 168.129148 ± 6.138549 | 87136234.666667 ± 167665.893554 | 113.887 | 1.1113 |
| naive | 128 | 3 | 168.053816 ± 6.122048 | 82023712.000000 ± 10821.111218 | 120.986 | 1.1118 |
| naive | 256 | 3 | 168.052348 ± 6.110502 | 82676352.000000 ± 3207.670806 | 120.031 | 1.1118 |
| naive | 512 | 0 | não medido / limite do kernel | — | — | — |
| otimizada | 32 | 3 | 164.749877 ± 22.254575 | 258307189.333333 ± 801464.670306 | 38.418 | 1.1341 |
| otimizada | 64 | 3 | 160.409282 ± 22.020902 | 112684234.666667 ± 1176064.232187 | 88.066 | 1.1648 |
| otimizada | 128 | 3 | 160.378833 ± 22.045591 | 85135136.000000 ± 6764.651654 | 116.564 | 1.1650 |
| otimizada | 256 | 3 | 160.353829 ± 22.045724 | 85836650.666667 ± 19113.467224 | 115.611 | 1.1652 |
| otimizada | 512 | 0 | não medido / limite do kernel | — | — | — |

Tempo interno acumulado da baseline em ciclos completos: **560.514 s**.
Os 200 s são ultrapassados no acumulado dos 3 ciclos de dez imagens,
não em cada imagem nem necessariamente em um único ciclo.
Não foram fabricados resultados para ciclos ou locais ainda não executados.

### Leitura dos resultados

- **naive**: menor total no local **256**, 168.052 s/ciclo; speedup total **1.112×**.
- **otimizada**: menor total no local **256**, 160.354 s/ciclo; speedup total **1.165×**.
- Em local 256, a razão entre kernel naive e otimizado foi **0.963×**; a otimizada não reduziu o tempo do kernel.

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
| naive | 165.381387 | 0.823361 | 0.082676 | 0.837338 | 167.969672 | 2259.874 |
| otimizada | 157.687707 | 0.822673 | 0.085837 | 0.837750 | 160.267992 | 2176.671 |

### Medição externa dos ciclos

| Versão | Ciclo | Wall dos processos (s) | User (s) | System (s) | Máximo RSS sequencial (KiB) |
|---|---:|---:|---:|---:|---:|
| serial | 1 | 196.430 | 188.930 | 7.200 | 514516 |
| serial | 2 | 192.680 | 185.910 | 6.640 | 514516 |
| serial | 3 | 191.080 | 184.470 | 6.450 | 514516 |
| naive | 1 | 231.550 | 202.920 | 27.670 | 1784104 |
| naive | 2 | 232.030 | 203.180 | 27.970 | 1784660 |
| naive | 3 | 219.350 | 191.130 | 27.330 | 1783992 |
| otimizada | 1 | 234.860 | 206.140 | 27.790 | 1783236 |
| otimizada | 2 | 231.960 | 203.100 | 28.010 | 1783492 |
| otimizada | 3 | 189.950 | 163.360 | 25.730 | 1783356 |

O wall externo das versões GPU inclui a varredura de locais. Não é o tempo
de uma única configuração nem substitui o total modelado acima.

### Memória local reportada por work-group

| Versão | Bytes (`CL_KERNEL_LOCAL_MEM_SIZE`) |
|---|---:|
| naive | 1 |
| otimizada | 176 |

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

- [Amostras por imagem](../OpenCL_Otimizado/resultados/ciclos_20261205_150150/amostras.csv).
- [Totais por ciclo](../OpenCL_Otimizado/resultados/ciclos_20261205_150150/ciclos.csv).
- [Pasta com todos os logs e time -v](../OpenCL_Otimizado/resultados/ciclos_20261205_150150/).
- [Metadados e ordem de entrada](../OpenCL_Otimizado/resultados/ciclos_20261205_150150/metadados.json).
- As imagens e os binários são ignorados pelo Git; fontes, scripts e logs de
  medição são pequenos e podem ser enviados ao repositório.
