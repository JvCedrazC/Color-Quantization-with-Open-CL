/* Um work-item por pixel. Arvore em memoria global, percurso com break. */
__attribute__((reqd_work_group_size(LOCAL_SIZE, 1, 1)))
__kernel void map_pixels(__global const uchar *src, __global uchar *dst,
                         __global const int *children, __global const uchar *rgb,
                         int n) {
    size_t p = get_global_id(0);
    if (p >= (size_t)n) return;
    uchar r = src[3*p], g = src[3*p+1], b = src[3*p+2];
    int node = 0;
    for (int bit = 128; bit; bit >>= 1) {
        int k = !!(g & bit)*4 + !!(r & bit)*2 + !!(b & bit);
        int next = children[8*node+k];
        if (next < 0) break;
        node = next;
    }
    dst[3*p] = rgb[3*node]; dst[3*p+1] = rgb[3*node+1]; dst[3*p+2] = rgb[3*node+2];
}
