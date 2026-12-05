/* Copia cooperativa da octree para __local: reuso entre todos os pixels
   do grupo. Tabelas pequenas em __constant e RGB com vload3/vstore3.
   Todos os itens chegam a barreira, inclusive os itens de padding. */
__attribute__((reqd_work_group_size(LOCAL_SIZE, 1, 1)))
__kernel void map_pixels(__global const uchar *src, __global uchar *dst,
                         __constant const int *children, __constant const uchar *rgb,
                         int n, int nodes, __local int *ch, __local uchar *col) {
    size_t lid = get_local_id(0), L = get_local_size(0);
    for (size_t i = lid; i < (size_t)nodes*8; i += L) ch[i] = children[i];
    for (size_t i = lid; i < (size_t)nodes*3; i += L) col[i] = rgb[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    size_t p = get_global_id(0);
    if (p >= (size_t)n) return;
    uchar3 c = vload3(p, src);
    int node = 0;
    for (int bit = 128; bit; bit >>= 1) {
        int k = !!(c.y & bit)*4 + !!(c.x & bit)*2 + !!(c.z & bit);
        int next = ch[8*node+k];
        if (next < 0) break;
        node = next;
    }
    vstore3(vload3((size_t)node, col), p, dst);
}
