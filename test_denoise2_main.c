/* test_denoise2_main.c — validate denoise2 single step vs ONNX ve_output.npy */
#include "engine.h"
#include "supertonic.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float *st_denoise2_run(st_ctx*,const float*,int,const float*,int,const float*,const float*,const float*,int);

/* read a raw float32 .bin */
static float *rdbin(const char *p,size_t *n){
    FILE *f=fopen(p,"rb"); if(!f){fprintf(stderr,"open %s\n",p);exit(1);}
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    float *d=malloc(sz); fread(d,1,sz,f); fclose(f); *n=sz/sizeof(float); return d;
}

int main(int argc,char**argv){
    const char *md = argc>1?argv[1]:"./weights";
    st_ctx *ctx=st_load(md); if(!ctx)return 1;
    size_t n;
    float *xt   = rdbin("/tmp/d2_xt.bin",&n);       /* [144,L] */
    float *te   = rdbin("/tmp/d2_te.bin",&n);       /* [256,T] */
    float *tm   = rdbin("/tmp/d2_tmask.bin",&n);    /* [T] */
    float *sttl = rdbin("/tmp/d2_style.bin",&n);    /* [256,50] */
    float *mask = rdbin("/tmp/d2_mask.bin",&n);     /* [L] */
    size_t Ln; float *dummy=rdbin("/tmp/d2_meta.bin",&Ln); int L=(int)dummy[0], T=(int)dummy[1];
    float *out=st_denoise2_run(ctx,xt,L,te,T,tm,sttl,mask,1);
    FILE *f=fopen("/tmp/d2_out.bin","wb"); fwrite(out,sizeof(float),(size_t)144*L,f); fclose(f);
    fprintf(stderr,"denoise2: wrote /tmp/d2_out.bin [144,%d]\n",L);
    free(out); st_free(ctx); return 0;
}
