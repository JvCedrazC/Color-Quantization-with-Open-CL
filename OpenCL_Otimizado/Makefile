CC = gcc
CFLAGS = -std=c11 -O2 -g -Wall -Wextra

.PHONY: all test benchmark
all: octree_otimizada ../OpenCL/octree_naive versoes/octree_serial

octree_otimizada: octree_otimizada.c otimizada.cl versoes/host.h versoes/octree_base.h
	$(CC) $(CFLAGS) $< -o $@ -lOpenCL -lm

../OpenCL/octree_naive: ../OpenCL/octree_naive.c ../OpenCL/naive.cl versoes/host.h versoes/octree_base.h
	$(CC) $(CFLAGS) $< -o $@ -lOpenCL -lm

versoes/octree_serial: versoes/serial.c versoes/octree_base.h
	$(CC) $(CFLAGS) $< -o $@ -lm

test: all
	python3 comparar_opencl.py --test-only

benchmark: all
	bash ../OpenCL/run_all.sh ../OpenCL/imagens_envio 3 /dev/shm/octree_saida.ppm
