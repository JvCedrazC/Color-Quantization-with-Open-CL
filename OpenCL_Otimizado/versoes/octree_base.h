/* Base derivada de Unidade_2/color_quantization_cedraz/color_quant.c.
   Mantem o comparador e a ordem de insercao do serial original.
   Correcoes: parser P6 binario e reinicializacao do pool. Sem dithering,
   como a chamada color_quant(im, c, 0) do original. */
#ifndef OCTREE_BASE_H
#define OCTREE_BASE_H
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <ctype.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct {
	int w, h;
	unsigned char *pix;
} image_t, *image;

int write_ppm(image im, char *fn)
{
	FILE *fp = fopen(fn, "wb");
	if (!fp) return 0;
	size_t bytes = (size_t)3 * (size_t)im->w * (size_t)im->h;
	int ok = fprintf(fp, "P6\n%d %d\n255\n", im->w, im->h) >= 0
	      && fwrite(im->pix, 1, bytes, fp) == bytes;
	if (fclose(fp) != 0) ok = 0;
	return ok;
}

image img_new(int w, int h)
{
	image im = malloc(sizeof(image_t) + (size_t)h * (size_t)w * 3);
	if (!im) return NULL;
	im->w = w; im->h = h;
	im->pix = (unsigned char *)(im + 1);
	return im;
}

int read_num(FILE *f)
{
    int c, n = 0;
    do {
        c = fgetc(f);
        if (c == '#') while ((c = fgetc(f)) != '\n' && c != EOF) {}
    } while (c != EOF && isspace(c));
    if (c == EOF || !isdigit(c)) return 0;
    do {
        if (n > (INT_MAX - (c - '0')) / 10) return 0;
        n = n * 10 + c - '0';
        c = fgetc(f);
    } while (c != EOF && isdigit(c));
    if (c == '\r') { int next = fgetc(f); if (next != '\n' && next != EOF) ungetc(next, f); }
    return c != EOF && isspace(c) ? n : 0;
}

image read_ppm(char *fn)
{
	FILE *fp = fopen(fn, "rb");
	int w, h, maxval;
	image im = 0;
	if (!fp) return 0;

	if (fgetc(fp) != 'P' || fgetc(fp) != '6' || !isspace(fgetc(fp)))
		goto bail;

	w = read_num(fp);
	h = read_num(fp);
	maxval = read_num(fp);
	if (w <= 0 || h <= 0 || maxval != 255 || (int64_t)w*h > INT_MAX/3) goto bail;

	im = img_new(w, h);
	if (!im) goto bail;
	size_t bytes = (size_t)3 * (size_t)w * (size_t)h;
	if (fread(im->pix, 1, bytes, fp) != bytes) {
		free(im);
		im = NULL;
	}
bail:
	if (fp) fclose(fp);
	return im;
}


#define ON_INHEAP	1

typedef struct oct_node_t oct_node_t, *oct_node;
struct oct_node_t{
	int64_t r, g, b; /* sum of all child node colors */
	int count, heap_idx;
	unsigned char n_kids, kid_idx, flags, depth;
	oct_node kids[8], parent;
};

typedef struct {
	int alloc, n;
	oct_node* buf;
} node_heap;

int cmp_node(oct_node a, oct_node b)
{
	if (a->n_kids < b->n_kids) return -1;
	if (a->n_kids > b->n_kids) return 1;

	int ac = a->count >> a->depth;
	int bc = b->count >> b->depth;
	return ac < bc ? -1 : ac > bc;
}

void down_heap(node_heap *h, oct_node p)
{
	int n = p->heap_idx, m;
	while (1) {
		m = n * 2;
		if (m >= h->n) break;
		if (m + 1 < h->n && cmp_node(h->buf[m], h->buf[m + 1]) > 0) m++;

		if (cmp_node(p, h->buf[m]) <= 0) break;

		h->buf[n] = h->buf[m];
		h->buf[n]->heap_idx = n;
		n = m;
	}
	h->buf[n] = p;
	p->heap_idx = n;
}

void up_heap(node_heap *h, oct_node p)
{
	int n = p->heap_idx;
	oct_node prev;

	while (n > 1) {
		prev = h->buf[n / 2];
		if (cmp_node(p, prev) >= 0) break;

		h->buf[n] = prev;
		prev->heap_idx = n;
		n /= 2;
	}
	h->buf[n] = p;
	p->heap_idx = n;
}

void heap_add(node_heap *h, oct_node p)
{
	if ((p->flags & ON_INHEAP)) {
		down_heap(h, p);
		up_heap(h, p);
		return;
	}

	p->flags |= ON_INHEAP;
	if (!h->n) h->n = 1;
	if (h->n >= h->alloc) {
		while (h->n >= h->alloc) h->alloc += 1024;
		h->buf = realloc(h->buf, sizeof(oct_node) * h->alloc);
	}

	p->heap_idx = h->n;
	h->buf[h->n++] = p;
	up_heap(h, p);
}

oct_node pop_heap(node_heap *h)
{
	if (h->n <= 1) return 0;

	oct_node ret = h->buf[1];
	h->buf[1] = h->buf[--h->n];

	h->buf[h->n] = 0;

	h->buf[1]->heap_idx = 1;
	down_heap(h, h->buf[1]);

	return ret;
}

static oct_node pool = 0;
static int pool_len = 0;
oct_node node_new(unsigned char idx, unsigned char depth, oct_node p)
{
	
	if (pool_len <= 1) {
		oct_node p = calloc(2048, sizeof(oct_node_t));
		p->parent = pool;
		pool = p;
		pool_len = 2047;
	}

	oct_node x = pool + pool_len--;
	x->kid_idx = idx;
	x->depth = depth;
	x->parent = p;
	if (p) p->n_kids++;
	return x;
}

void node_free(void)
{
    pool_len = 0;
	oct_node p;
	while (pool) {
		p = pool->parent;
		free(pool);
		pool = p;
	}
}

oct_node node_insert(oct_node root, unsigned char *pix)
{
	unsigned char i, bit, depth = 0;

	for (bit = 1 << 7; ++depth < 8; bit >>= 1) {
		i = !!(pix[1] & bit) * 4 + !!(pix[0] & bit) * 2 + !!(pix[2] & bit);
		if (!root->kids[i])
			root->kids[i] = node_new(i, depth, root);

		root = root->kids[i];
	}

	root->r += pix[0];
	root->g += pix[1];
	root->b += pix[2];
	root->count++;
	return root;
}

oct_node node_fold(oct_node p)
{
	if (p->n_kids) abort();
	oct_node q = p->parent;
	q->count += p->count;

	q->r += p->r;
	q->g += p->g;
	q->b += p->b;
	q->n_kids --;
	q->kids[p->kid_idx] = 0;
	return q;
}

void color_replace(oct_node root, unsigned char *pix)
{
	unsigned char i, bit;

	for (bit = 1 << 7; bit; bit >>= 1) {
		i = !!(pix[1] & bit) * 4 + !!(pix[0] & bit) * 2 + !!(pix[2] & bit);
		if (!root->kids[i]) break;
		root = root->kids[i];
	}

	pix[0] = root->r;
	pix[1] = root->g;
	pix[2] = root->b;
}


static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}
static oct_node make_palette(image im, int colors, node_heap *heap) {
    oct_node root = node_new(0, 0, 0);
    for (int i = 0; i < im->w * im->h; ++i)
        heap_add(heap, node_insert(root, im->pix + 3*i));
    while (heap->n > colors + 1)
        heap_add(heap, node_fold(pop_heap(heap)));
    for (int i = 1; i < heap->n; ++i) {
        oct_node n = heap->buf[i];
        double c = n->count;
        n->r = n->r/c + .5; n->g = n->g/c + .5; n->b = n->b/c + .5;
    }
    return root;
}
#endif

