/* Host compartilhado pelas duas versoes; a base CPU e identica ao serial enviado. */
#define _POSIX_C_SOURCE 200809L
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include "octree_base.h"
#define CHECK_CL(e, msg) do { cl_int code_ = (e); if (code_ != CL_SUCCESS) { fprintf(stderr, "ERRO OpenCL %s: %d\n", msg, code_); exit(1); } } while (0)
#define SET(i, v) CHECK_CL(clSetKernelArg(kernel, i, sizeof(v), &(v)), "clSetKernelArg " #i)
static int node_count(oct_node n) {
    int c = 1;
    for (int i=0;i<8;i++) if (n->kids[i]) c += node_count(n->kids[i]);
    return c;
}
static void flatten_tree(oct_node n, int index, int *next, int *ch, unsigned char *rgb) {
    rgb[3*index]=n->r; rgb[3*index+1]=n->g; rgb[3*index+2]=n->b;
    for (int i=0;i<8;i++) {
        ch[8*index+i]=-1;
        if (n->kids[i]) {
            int j=(*next)++;
            ch[8*index+i]=j;
            flatten_tree(n->kids[i],j,next,ch,rgb);
        }
    }
}
static double event_time(cl_event ev) {
    cl_ulong a,b;
    CHECK_CL(clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_START,sizeof a,&a,NULL),"event start");
    CHECK_CL(clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_END,sizeof b,&b,NULL),"event end");
    CHECK_CL(clReleaseEvent(ev),"release event");
    return (double)(b-a);
}
static cl_device_id get_device(void) {
    cl_uint n;
    CHECK_CL(clGetPlatformIDs(0,NULL,&n),"platform count");
    cl_platform_id *p=malloc(n*sizeof *p);
    if (!p || !n) { fprintf(stderr,"Sem plataforma OpenCL\n"); exit(1); }
    CHECK_CL(clGetPlatformIDs(n,p,NULL),"platform list");
    cl_device_id d=NULL;
    for (cl_uint i=0;i<n && !d;i++) {
        cl_int e=clGetDeviceIDs(p[i],CL_DEVICE_TYPE_GPU,1,&d,NULL);
        if (e==CL_DEVICE_NOT_FOUND) d=NULL;
        else CHECK_CL(e,"GPU");
    }
    free(p);
    if (!d) { fprintf(stderr,"Nenhuma GPU OpenCL\n"); exit(1); }
    return d;
}
static char *kernel_source(const char *exe, size_t *length) {
    char path[4096];
    ssize_t n=readlink("/proc/self/exe",path,sizeof path-1);
    if (n<0) { snprintf(path,sizeof path,"%s",exe); } else path[n]=0;
    char *end=strrchr(path,'/');
    if (end) *++end=0; else path[0]=0;
    if (strlen(path)+strlen(KERNEL_NAME)+1 >= sizeof path) exit(1);
    strcat(path,KERNEL_NAME);
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); exit(1); }
    fseek(f,0,SEEK_END); long len=ftell(f); rewind(f);
    if (len<0) exit(1);
    char *s=malloc((size_t)len+1);
    if (!s || fread(s,1,len,f)!=(size_t)len) exit(1);
    s[len]=0; fclose(f); *length=len; return s;
}
static int number(const char *s, int lo, int hi) {
    char *end; long n=strtol(s,&end,10);
    if (!*s || *end || n<lo || n>hi) { fprintf(stderr,"Parametro invalido: %s\n",s); exit(1); }
    return (int)n;
}
int main(int argc,char **argv) {
    if (argc<4 || argc>6) { fprintf(stderr,"Uso: %s entrada.ppm cores saida.ppm [local=256] [reps=3]\n",argv[0]); return 1; }
    int colors=number(argv[2],1,65536);
    int sweep=argc>4 && strcmp(argv[4],"all")==0;
    size_t requested=sweep ? 32 : (argc>4 ? number(argv[4],32,512) : 256);
    if (requested!=32 && requested!=64 && requested!=128 && requested!=256 && requested!=512) return 1;
    int reps=argc>5 ? number(argv[5],1,10000) : 3;
    image im=read_ppm(argv[1]);
    if (!im) { fprintf(stderr,"PPM P6 invalido: %s\n",argv[1]); return 1; }
    size_t bytes=(size_t)im->w*im->h*3;
    int pixels=im->w*im->h;
    unsigned char *out=malloc(bytes), *ref=malloc(bytes);
    if (!out || !ref) return 1;
    double start=seconds(), cpu0=start;
    node_heap heap={0}; oct_node root=make_palette(im,colors,&heap);
    int nodes=node_count(root), next=1;
    size_t cb=(size_t)nodes*8*sizeof(int), rb=(size_t)nodes*3;
    int *ch=malloc(cb); unsigned char *rgb=malloc(rb);
    if (!ch || !rgb) return 1;
    flatten_tree(root,0,&next,ch,rgb);
    double cpu=seconds()-cpu0;
    memcpy(ref,im->pix,bytes);
    for (int i=0;i<pixels;i++) color_replace(root,ref+3*i);
    for (size_t local=requested; local <= (sweep ? 512 : requested); local*=2) {
    double setup_start=seconds();
    cl_device_id device=get_device(); cl_int err;
    char name[256]; cl_uint cu; cl_ulong lm,cm;
    size_t wg, wi[3];
    CHECK_CL(clGetDeviceInfo(device,CL_DEVICE_NAME,sizeof name,name,NULL),"device name");
    CHECK_CL(clGetDeviceInfo(device,CL_DEVICE_MAX_COMPUTE_UNITS,sizeof cu,&cu,NULL),"CU");
    CHECK_CL(clGetDeviceInfo(device,CL_DEVICE_LOCAL_MEM_SIZE,sizeof lm,&lm,NULL),"local memory");
    CHECK_CL(clGetDeviceInfo(device,CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE,sizeof cm,&cm,NULL),"constant memory");
    CHECK_CL(clGetDeviceInfo(device,CL_DEVICE_MAX_WORK_GROUP_SIZE,sizeof wg,&wg,NULL),"max WG");
    CHECK_CL(clGetDeviceInfo(device,CL_DEVICE_MAX_WORK_ITEM_SIZES,sizeof wi,wi,NULL),"max items");
    if (local>wg || local>wi[0]) { fprintf(stderr,"Local nao suportado\n"); return 1; }
    if (OPTIMIZED && (cb>cm || rb>cm || cb+rb>lm)) { fprintf(stderr,"Octree excede memoria local/constante. Use menos cores ou a naive.\n"); return 1; }
    cl_context context=clCreateContext(NULL,1,&device,NULL,NULL,&err); CHECK_CL(err,"context");
    cl_command_queue queue=clCreateCommandQueue(context,device,CL_QUEUE_PROFILING_ENABLE,&err); CHECK_CL(err,"queue");
    size_t len; char *src=kernel_source(argv[0],&len);
    cl_program program=clCreateProgramWithSource(context,1,(const char **)&src,&len,&err); CHECK_CL(err,"program");
    free(src);
    /* Especializa a configuracao explicitamente; o driver escolhia maximo 256
       sem reqd_work_group_size, apesar de o dispositivo aceitar ate 1024. */
    char options[96];
    snprintf(options,sizeof options,"-cl-std=CL1.2 -DLOCAL_SIZE=%zu",local);
    err=clBuildProgram(program,1,&device,options,NULL,NULL);
    if (err!=CL_SUCCESS) {
        size_t n; CHECK_CL(clGetProgramBuildInfo(program,device,CL_PROGRAM_BUILD_LOG,0,NULL,&n),"build log size");
        char *log=calloc(n+1,1); if (!log) exit(1);
        CHECK_CL(clGetProgramBuildInfo(program,device,CL_PROGRAM_BUILD_LOG,n,log,NULL),"build log");
        fprintf(stderr,"%s\n",log); free(log);
    }
    CHECK_CL(err,"build program");
    cl_kernel kernel=clCreateKernel(program,"map_pixels",&err); CHECK_CL(err,"kernel");
    CHECK_CL(clGetKernelWorkGroupInfo(kernel,device,CL_KERNEL_WORK_GROUP_SIZE,sizeof wg,&wg,NULL),"kernel max WG");
    if (local>wg) {
        fprintf(stderr,"UNSUPPORTED: local %zu excede limite do kernel %zu\n",local,wg);
        CHECK_CL(clReleaseKernel(kernel),"release skipped kernel");
        CHECK_CL(clReleaseProgram(program),"release skipped program");
        CHECK_CL(clReleaseCommandQueue(queue),"release skipped queue");
        CHECK_CL(clReleaseContext(context),"release skipped context");
        if (sweep) continue;
        return 77;
    }
    cl_ulong private_bytes;
    size_t multiple;
    CHECK_CL(clGetKernelWorkGroupInfo(kernel,device,CL_KERNEL_PRIVATE_MEM_SIZE,sizeof private_bytes,&private_bytes,NULL),"private memory");
    CHECK_CL(clGetKernelWorkGroupInfo(kernel,device,CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,sizeof multiple,&multiple,NULL),"preferred multiple");
    printf("KERNEL_MAX_WG: %zu\nPREFERRED_MULTIPLE: %zu\nPRIVATE_BYTES: %llu\n",
           wg,multiple,(unsigned long long)private_bytes);
    cl_mem in=clCreateBuffer(context,CL_MEM_READ_ONLY,bytes,NULL,&err); CHECK_CL(err,"buffer input");
    cl_mem dst=clCreateBuffer(context,CL_MEM_WRITE_ONLY,bytes,NULL,&err); CHECK_CL(err,"buffer output");
    cl_mem children=clCreateBuffer(context,CL_MEM_READ_ONLY,cb,NULL,&err); CHECK_CL(err,"buffer children");
    cl_mem palette=clCreateBuffer(context,CL_MEM_READ_ONLY,rb,NULL,&err); CHECK_CL(err,"buffer palette");
    SET(0,in); SET(1,dst); SET(2,children); SET(3,palette); SET(4,pixels);
    if (OPTIMIZED) {
        SET(5,nodes);
        CHECK_CL(clSetKernelArg(kernel,6,cb,NULL),"local children");
        CHECK_CL(clSetKernelArg(kernel,7,rb,NULL),"local colors");
    }
    double setup=seconds()-setup_start;
    printf("DEVICE: %s\nCU: %u\nLOCAL_MEM: %llu\nCONSTANT_MEM: %llu\nNODES: %d\nCPU_PALETTE_S: %.9f\nSETUP_S: %.9f\n",
           name,cu,(unsigned long long)lm,(unsigned long long)cm,nodes,cpu,setup);
    size_t global=((size_t)pixels+local-1)/local*local;
    /* Warm-up separado: primeira amostra tem total frio, as seguintes GPU warm. */
    for (int i=0;i<reps;i++) {
        double wall=seconds(), h2d=0; cl_event ev;
        CHECK_CL(clEnqueueWriteBuffer(queue,in,CL_TRUE,0,bytes,im->pix,0,NULL,&ev),"write input"); h2d+=event_time(ev);
        CHECK_CL(clEnqueueWriteBuffer(queue,children,CL_TRUE,0,cb,ch,0,NULL,&ev),"write tree"); h2d+=event_time(ev);
        CHECK_CL(clEnqueueWriteBuffer(queue,palette,CL_TRUE,0,rb,rgb,0,NULL,&ev),"write colors"); h2d+=event_time(ev);
        CHECK_CL(clEnqueueNDRangeKernel(queue,kernel,1,NULL,&global,&local,0,NULL,&ev),"enqueue kernel");
        CHECK_CL(clFinish(queue),"finish kernel"); double kn=event_time(ev);
        CHECK_CL(clEnqueueReadBuffer(queue,dst,CL_TRUE,0,bytes,out,0,NULL,&ev),"read image"); double d2h=event_time(ev);
        CHECK_CL(clFinish(queue),"finish read");
        wall=seconds()-wall;
        /* Recurso de memoria consultado apos configurar os argumentos locais. */
        cl_ulong used;
        CHECK_CL(clGetKernelWorkGroupInfo(kernel,device,CL_KERNEL_LOCAL_MEM_SIZE,sizeof used,&used,NULL),"kernel local usage");
        printf("SAMPLE,%s,%zu,%d,%.0f,%.9f,%.9f,%.9f,%.9f,%.9f,%.6f,%llu\n",
               OPTIMIZED ? "otimizada":"naive",local,i,kn,h2d/1e9,d2h/1e9,wall,
               cpu+setup+wall,cpu,6.0*pixels/kn,(unsigned long long)used);
    }
    size_t diff=0; for(size_t i=0;i<bytes;i++) diff+=(out[i]!=ref[i]);
    printf("VALIDACAO_BYTES_DIFERENTES: %zu\n",diff);
    int ok=!diff && write_ppm(&(image_t){im->w,im->h,out},argv[3]);
    CHECK_CL(clReleaseMemObject(in),"release input");
    CHECK_CL(clReleaseMemObject(dst),"release output");
    CHECK_CL(clReleaseMemObject(children),"release children");
    CHECK_CL(clReleaseMemObject(palette),"release palette");
    CHECK_CL(clReleaseKernel(kernel),"release kernel");
    CHECK_CL(clReleaseProgram(program),"release program");
    CHECK_CL(clReleaseCommandQueue(queue),"release queue");
    CHECK_CL(clReleaseContext(context),"release context");
    if (!ok) { fprintf(stderr,"Falha de validacao ou escrita da saida\n"); return 1; }
    }
    node_free(); free(heap.buf); free(ch); free(rgb); free(ref); free(out); free(im);
    return 0;
}
