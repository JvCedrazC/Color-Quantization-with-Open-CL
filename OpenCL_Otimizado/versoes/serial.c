#define _POSIX_C_SOURCE 200809L
#include "octree_base.h"
int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "Uso: %s entrada.ppm cores saida.ppm\n", argv[0]); return 1; }
    int colors = atoi(argv[2]);
    if (colors < 1 || colors > 65536) return 1;
    image im = read_ppm(argv[1]);
    if (!im) { fprintf(stderr, "PPM invalido: %s\n", argv[1]); return 1; }
    node_heap heap = {0};
    double t = seconds();
    oct_node root = make_palette(im, colors, &heap);
    for (int i = 0; i < im->w * im->h; ++i) color_replace(root, im->pix + 3*i);
    printf("SERIAL_S: %.9f\n", seconds()-t);
    int ok = write_ppm(im, argv[3]);
    node_free(); free(heap.buf); free(im);
    return ok ? 0 : 1;
}
