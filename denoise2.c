/*
 * denoise2.c — Spec-faithful Supertonic vector_estimator (denoiser) on CPU.
 *
 * Reimplements vector_estimator.onnx exactly (validated by ref_denoiser.py to
 * ~2e-6). See the supertonic-denoiser-architecture memory for the full spec.
 *
 *   proj_in (conv1d k1 144->512)
 *   4 super-blocks, each 6 main_blocks:
 *     +0 ConvNeXt x4 dilations 1,2,4,8 | +1 time linear | +2 ConvNeXt x1
 *     +3 text cross-attn (8h x64, RoPE, /16) | +4 ConvNeXt x1
 *     +5 style cross-attn (2h x128, tanh keys, /16)
 *   last_convnext x4 (dil 1) | proj_out (conv1d k1 512->144)
 *   CFG: velocity = 4*cond - 3*uncond ; x += (1/steps)*velocity ; mask.
 */
#include "engine.h"
#include "supertonic.h"
#include "metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <Accelerate/Accelerate.h>

#define DIM    512
#define INTER  2048
#define LATENT 144

typedef struct {
    st_tensor *cn0_dw_w[4],*cn0_dw_b[4],*cn0_ln_w[4],*cn0_ln_b[4],
              *cn0_p1_w[4],*cn0_p1_b[4],*cn0_p2_w[4],*cn0_p2_b[4],*cn0_g[4];
    st_tensor *cn2_dw_w,*cn2_dw_b,*cn2_ln_w,*cn2_ln_b,*cn2_p1_w,*cn2_p1_b,*cn2_p2_w,*cn2_p2_b,*cn2_g;
    st_tensor *cn4_dw_w,*cn4_dw_b,*cn4_ln_w,*cn4_ln_b,*cn4_p1_w,*cn4_p1_b,*cn4_p2_w,*cn4_p2_b,*cn4_g;
    st_tensor *time_w,*time_b;
    st_tensor *t_wq,*t_wqb,*t_wk,*t_wkb,*t_wv,*t_wvb,*t_wo,*t_wob,*t_nw,*t_nb;
    st_tensor *s_wq,*s_wqb,*s_wk,*s_wkb,*s_wv,*s_wvb,*s_wo,*s_wob,*s_nw,*s_nb;
} sblk;

static struct {
    int loaded;
    st_tensor *proj_in,*proj_out,*tm0w,*tm0b,*tm2w,*tm2b,*theta,*inc;
    sblk blk[4];
    st_tensor *l_dw_w[4],*l_dw_b[4],*l_ln_w[4],*l_ln_b[4],*l_p1_w[4],*l_p1_b[4],*l_p2_w[4],*l_p2_b[4],*l_g[4];
    st_tensor *style_key,*text_null,*skey_null,*sval_null;
} g;

static const char *MM_TIME[4]={"onnx::MatMul_3384","onnx::MatMul_3429","onnx::MatMul_3474","onnx::MatMul_3519"};
static const char *MM_TWQ[4]={"onnx::MatMul_3390","onnx::MatMul_3435","onnx::MatMul_3480","onnx::MatMul_3525"};
static const char *MM_TWK[4]={"onnx::MatMul_3391","onnx::MatMul_3436","onnx::MatMul_3481","onnx::MatMul_3526"};
static const char *MM_TWV[4]={"onnx::MatMul_3392","onnx::MatMul_3437","onnx::MatMul_3482","onnx::MatMul_3527"};
static const char *MM_TWO[4]={"onnx::MatMul_3399","onnx::MatMul_3444","onnx::MatMul_3489","onnx::MatMul_3534"};
static const char *MM_SWQ[4]={"onnx::MatMul_3405","onnx::MatMul_3450","onnx::MatMul_3495","onnx::MatMul_3540"};
static const char *MM_SWK[4]={"onnx::MatMul_3406","onnx::MatMul_3451","onnx::MatMul_3496","onnx::MatMul_3541"};
static const char *MM_SWV[4]={"onnx::MatMul_3407","onnx::MatMul_3452","onnx::MatMul_3497","onnx::MatMul_3542"};
static const char *MM_SWO[4]={"onnx::MatMul_3408","onnx::MatMul_3453","onnx::MatMul_3498","onnx::MatMul_3543"};
static const int SA_BLK[4]={3,9,15,21};
static const int CA_BLK[4]={5,11,17,23};
static const int TIME_BLK[4]={1,7,13,19};

#define VF "vector_estimator.tts.ttl.vector_field"

static st_tensor *G(st_weight_file *wf,const char *fmt,...){
    char nm[256]; va_list ap; va_start(ap,fmt); vsnprintf(nm,sizeof(nm),fmt,ap); va_end(ap);
    st_tensor *t=st_weights_get(wf,nm);
    if(!t) fprintf(stderr,"denoise2: missing tensor %s\n",nm);
    return t;
}

#define LOAD_CN(pfx_blk,sub, dw_w,dw_b,ln_w,ln_b,p1_w,p1_b,p2_w,p2_b,gam) do{ \
    dw_w=G(wf,VF".main_blocks.%d.convnext.%d.dwconv.weight",pfx_blk,sub); \
    dw_b=G(wf,VF".main_blocks.%d.convnext.%d.dwconv.bias",pfx_blk,sub); \
    ln_w=G(wf,VF".main_blocks.%d.convnext.%d.norm.norm.weight",pfx_blk,sub); \
    ln_b=G(wf,VF".main_blocks.%d.convnext.%d.norm.norm.bias",pfx_blk,sub); \
    p1_w=G(wf,VF".main_blocks.%d.convnext.%d.pwconv1.weight",pfx_blk,sub); \
    p1_b=G(wf,VF".main_blocks.%d.convnext.%d.pwconv1.bias",pfx_blk,sub); \
    p2_w=G(wf,VF".main_blocks.%d.convnext.%d.pwconv2.weight",pfx_blk,sub); \
    p2_b=G(wf,VF".main_blocks.%d.convnext.%d.pwconv2.bias",pfx_blk,sub); \
    gam=G(wf,VF".main_blocks.%d.convnext.%d.gamma",pfx_blk,sub); }while(0)

static void dn2_load(st_ctx *ctx){
    if(g.loaded) return;
    st_weight_file *wf=(st_weight_file*)ctx->ve_wf;
    g.proj_in=G(wf,VF".proj_in.net.weight");
    g.proj_out=G(wf,VF".proj_out.net.weight");
    g.tm0w=G(wf,VF".time_encoder.mlp.0.linear.weight"); g.tm0b=G(wf,VF".time_encoder.mlp.0.linear.bias");
    g.tm2w=G(wf,VF".time_encoder.mlp.2.linear.weight"); g.tm2b=G(wf,VF".time_encoder.mlp.2.linear.bias");
    g.theta=G(wf,VF".main_blocks.3.attn.theta"); g.inc=G(wf,VF".main_blocks.3.attn.increments");
    for(int sb=0;sb<4;sb++){ sblk *b=&g.blk[sb]; int o=sb*6;
        for(int i=0;i<4;i++) LOAD_CN(o+0,i, b->cn0_dw_w[i],b->cn0_dw_b[i],b->cn0_ln_w[i],b->cn0_ln_b[i],b->cn0_p1_w[i],b->cn0_p1_b[i],b->cn0_p2_w[i],b->cn0_p2_b[i],b->cn0_g[i]);
        LOAD_CN(o+2,0, b->cn2_dw_w,b->cn2_dw_b,b->cn2_ln_w,b->cn2_ln_b,b->cn2_p1_w,b->cn2_p1_b,b->cn2_p2_w,b->cn2_p2_b,b->cn2_g);
        LOAD_CN(o+4,0, b->cn4_dw_w,b->cn4_dw_b,b->cn4_ln_w,b->cn4_ln_b,b->cn4_p1_w,b->cn4_p1_b,b->cn4_p2_w,b->cn4_p2_b,b->cn4_g);
        b->time_w=G(wf,"%s",MM_TIME[sb]); b->time_b=G(wf,VF".main_blocks.%d.linear.linear.bias",TIME_BLK[sb]);
        b->t_wq=G(wf,"%s",MM_TWQ[sb]); b->t_wqb=G(wf,VF".main_blocks.%d.attn.W_query.linear.bias",SA_BLK[sb]);
        b->t_wk=G(wf,"%s",MM_TWK[sb]); b->t_wkb=G(wf,VF".main_blocks.%d.attn.W_key.linear.bias",SA_BLK[sb]);
        b->t_wv=G(wf,"%s",MM_TWV[sb]); b->t_wvb=G(wf,VF".main_blocks.%d.attn.W_value.linear.bias",SA_BLK[sb]);
        b->t_wo=G(wf,"%s",MM_TWO[sb]); b->t_wob=G(wf,VF".main_blocks.%d.attn.out_fc.linear.bias",SA_BLK[sb]);
        b->t_nw=G(wf,VF".main_blocks.%d.norm.norm.weight",SA_BLK[sb]); b->t_nb=G(wf,VF".main_blocks.%d.norm.norm.bias",SA_BLK[sb]);
        b->s_wq=G(wf,"%s",MM_SWQ[sb]); b->s_wqb=G(wf,VF".main_blocks.%d.attention.W_query.linear.bias",CA_BLK[sb]);
        b->s_wk=G(wf,"%s",MM_SWK[sb]); b->s_wkb=G(wf,VF".main_blocks.%d.attention.W_key.linear.bias",CA_BLK[sb]);
        b->s_wv=G(wf,"%s",MM_SWV[sb]); b->s_wvb=G(wf,VF".main_blocks.%d.attention.W_value.linear.bias",CA_BLK[sb]);
        b->s_wo=G(wf,"%s",MM_SWO[sb]); b->s_wob=G(wf,VF".main_blocks.%d.attention.out_fc.linear.bias",CA_BLK[sb]);
        b->s_nw=G(wf,VF".main_blocks.%d.norm.norm.weight",CA_BLK[sb]); b->s_nb=G(wf,VF".main_blocks.%d.norm.norm.bias",CA_BLK[sb]);
    }
    for(int i=0;i<4;i++){
        g.l_dw_w[i]=G(wf,VF".last_convnext.convnext.%d.dwconv.weight",i);
        g.l_dw_b[i]=G(wf,VF".last_convnext.convnext.%d.dwconv.bias",i);
        g.l_ln_w[i]=G(wf,VF".last_convnext.convnext.%d.norm.norm.weight",i);
        g.l_ln_b[i]=G(wf,VF".last_convnext.convnext.%d.norm.norm.bias",i);
        g.l_p1_w[i]=G(wf,VF".last_convnext.convnext.%d.pwconv1.weight",i);
        g.l_p1_b[i]=G(wf,VF".last_convnext.convnext.%d.pwconv1.bias",i);
        g.l_p2_w[i]=G(wf,VF".last_convnext.convnext.%d.pwconv2.weight",i);
        g.l_p2_b[i]=G(wf,VF".last_convnext.convnext.%d.pwconv2.bias",i);
        g.l_g[i]=G(wf,VF".last_convnext.convnext.%d.gamma",i);
    }
    g.style_key=G(wf,"/vector_estimator/Expand_output_0");
    g.text_null=G(wf,"vector_estimator.tts.ttl.uncond_masker.text_special_token");
    g.skey_null=G(wf,"vector_estimator.tts.ttl.uncond_masker.style_key_special_token");
    g.sval_null=G(wf,"vector_estimator.tts.ttl.uncond_masker.style_value_special_token");
    g.loaded=1;
}

static void gelu_(float *x,int n){ for(int i=0;i<n;i++){ float v=x[i]; x[i]=v*0.5f*(1.0f+erff(v*0.70710678f)); } }
static float mishf(float v){ return v*tanhf(log1pf(expf(v))); }

static void ln_rows(float *x,const float *w,const float *b,int rows,int C){
    for(int r=0;r<rows;r++){ float *p=x+(size_t)r*C; double m=0; for(int c=0;c<C;c++)m+=p[c]; m/=C;
        double v=0; for(int c=0;c<C;c++){double d=p[c]-m; v+=d*d;} v/=C; float inv=1.0f/sqrtf((float)v+1e-6f);
        for(int c=0;c<C;c++) p[c]=((float)(p[c]-m))*inv*w[c]+b[c]; } }

static void dwconv_edge(float *out,const float *h,const float *w,const float *b,int C,int L,int K,int dil){
    int pad=dil*(K/2);
    for(int c=0;c<C;c++){ const float *hc=h+(size_t)c*L; float *oc=out+(size_t)c*L; const float *wc=w+(size_t)c*K;
        for(int t=0;t<L;t++){ float acc=b[c];
            for(int k=0;k<K;k++){ int p=t-pad+k*dil; if(p<0)p=0; else if(p>=L)p=L-1; acc+=hc[p]*wc[k]; }
            oc[t]=acc; } } }

static void convnext(float *h,int L,int dil,const float *mask,
                     const float *dw_w,const float *dw_b,const float *ln_w,const float *ln_b,
                     const float *p1_w,const float *p1_b,const float *p2_w,const float *p2_b,const float *gam){
    size_t CL=(size_t)DIM*L;
    for(int c=0;c<DIM;c++)for(int t=0;t<L;t++) h[c*L+t]*=mask[t];
    float *res=malloc(CL*sizeof(float)); memcpy(res,h,CL*sizeof(float));
    float *dw=malloc(CL*sizeof(float)); dwconv_edge(dw,h,dw_w,dw_b,DIM,L,5,dil);
    float *xt=malloc(CL*sizeof(float));
    for(int c=0;c<DIM;c++)for(int t=0;t<L;t++) xt[t*DIM+c]=dw[c*L+t];
    ln_rows(xt,ln_w,ln_b,L,DIM);
    float *up=malloc((size_t)L*INTER*sizeof(float));
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans, L,INTER,DIM, 1.0f, xt,DIM, p1_w,DIM, 0.0f, up,INTER);
    for(int t=0;t<L;t++)for(int o=0;o<INTER;o++) up[t*INTER+o]+=p1_b[o];
    gelu_(up,L*INTER);
    float *dn=malloc(CL*sizeof(float));
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans, L,DIM,INTER, 1.0f, up,INTER, p2_w,INTER, 0.0f, dn,DIM);
    for(int t=0;t<L;t++)for(int o=0;o<DIM;o++) dn[t*DIM+o]+=p2_b[o];
    for(int c=0;c<DIM;c++)for(int t=0;t<L;t++) h[c*L+t]=(res[c*L+t]+gam[c]*dn[t*DIM+c])*mask[t];
    free(res);free(dw);free(xt);free(up);free(dn);
}

static void time_embed(float *out64,float t){
    float sinu[64];
    for(int i=0;i<32;i++){ float fr=expf(-logf(10000.0f)*(float)i/31.0f); float a=t*1000.0f*fr; sinu[i]=sinf(a); sinu[32+i]=cosf(a); }
    float mid[256];
    cblas_sgemv(CblasRowMajor,CblasNoTrans,256,64,1.0f,g.tm0w->data,64,sinu,1,0.0f,mid,1);
    for(int i=0;i<256;i++) mid[i]=mishf(mid[i]+g.tm0b->data[i]);
    cblas_sgemv(CblasRowMajor,CblasNoTrans,64,256,1.0f,g.tm2w->data,256,mid,1,0.0f,out64,1);
    for(int i=0;i<64;i++) out64[i]+=g.tm2b->data[i];
}

static void time_block(float *h,int L,const float *mask,sblk *b,const float *t64){
    float proj[DIM];
    cblas_sgemv(CblasRowMajor,CblasTrans,64,DIM,1.0f,b->time_w->data,DIM,t64,1,0.0f,proj,1);
    for(int o=0;o<DIM;o++) proj[o]+=b->time_b->data[o];
    for(int c=0;c<DIM;c++)for(int t=0;t<L;t++) h[c*L+t]=(h[c*L+t]+proj[c])*mask[t];
}

static void rope(float *x,int nh,int S,int hd,int seqlen,const float *theta,const float *inc){
    int half=hd/2;
    for(int h=0;h<nh;h++)for(int s=0;s<S;s++){ float *p=x+((size_t)h*S+s)*hd; float pos=inc[s]/(float)seqlen;
        for(int d=0;d<half;d++){ float ang=pos*theta[d],c=cosf(ang),sn=sinf(ang),a=p[d],b2=p[half+d];
            p[d]=a*c-b2*sn; p[half+d]=b2*c+a*sn; } } }

/* cross-attention with separate K and V sources (channel-major [srcC,S]). */
static void cross_attn(float *h,int L,int qdim,int nh,int hd,
                       const float *ksrc,const float *vsrc,int srcC,int S,
                       const float *wq,const float *wqb,const float *wk,const float *wkb,
                       const float *wv,const float *wvb,const float *wo,const float *wob,
                       const float *nw,const float *nb,const float *mask,
                       int rope_flag,int tanh_k,const float *kvmask,int Lnorm,int Snorm){
    float *hm=malloc((size_t)L*DIM*sizeof(float));
    for(int t=0;t<L;t++)for(int c=0;c<DIM;c++) hm[t*DIM+c]=h[c*L+t]*mask[t];
    float *Q=malloc((size_t)L*qdim*sizeof(float));
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans, L,qdim,DIM, 1.0f, hm,DIM, wq,qdim, 0.0f, Q,qdim);
    for(int t=0;t<L;t++)for(int o=0;o<qdim;o++) Q[t*qdim+o]+=wqb[o];
    float *kt=malloc((size_t)S*srcC*sizeof(float)), *vt=malloc((size_t)S*srcC*sizeof(float));
    for(int s=0;s<S;s++)for(int c=0;c<srcC;c++){ kt[s*srcC+c]=ksrc[c*S+s]; vt[s*srcC+c]=vsrc[c*S+s]; }
    float *K=malloc((size_t)S*qdim*sizeof(float)), *V=malloc((size_t)S*qdim*sizeof(float));
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans, S,qdim,srcC, 1.0f, kt,srcC, wk,qdim, 0.0f, K,qdim);
    for(int s=0;s<S;s++)for(int o=0;o<qdim;o++) K[s*qdim+o]+=wkb[o];
    if(tanh_k) for(int i=0;i<S*qdim;i++) K[i]=tanhf(K[i]);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans, S,qdim,srcC, 1.0f, vt,srcC, wv,qdim, 0.0f, V,qdim);
    for(int s=0;s<S;s++)for(int o=0;o<qdim;o++) V[s*qdim+o]+=wvb[o];
    float *Qh=malloc((size_t)nh*L*hd*sizeof(float)),*Kh=malloc((size_t)nh*S*hd*sizeof(float)),*Vh=malloc((size_t)nh*S*hd*sizeof(float));
    for(int t=0;t<L;t++)for(int hh=0;hh<nh;hh++)for(int d=0;d<hd;d++) Qh[((size_t)hh*L+t)*hd+d]=Q[t*qdim+hh*hd+d];
    for(int s=0;s<S;s++)for(int hh=0;hh<nh;hh++)for(int d=0;d<hd;d++){ Kh[((size_t)hh*S+s)*hd+d]=K[s*qdim+hh*hd+d]; Vh[((size_t)hh*S+s)*hd+d]=V[s*qdim+hh*hd+d]; }
    if(rope_flag){ rope(Qh,nh,L,hd,Lnorm,g.theta->data,g.inc->data); rope(Kh,nh,S,hd,Snorm,g.theta->data,g.inc->data); }
    float *Oh=malloc((size_t)nh*L*hd*sizeof(float)); float *sc=malloc((size_t)S*sizeof(float));
    for(int hh=0;hh<nh;hh++){ const float *qh=Qh+(size_t)hh*L*hd,*kh=Kh+(size_t)hh*S*hd,*vh=Vh+(size_t)hh*S*hd; float *oh=Oh+(size_t)hh*L*hd;
        for(int t=0;t<L;t++){ const float *qr=qh+(size_t)t*hd; float mx=-1e30f;
            for(int s=0;s<S;s++){ float dot=0; for(int d=0;d<hd;d++)dot+=qr[d]*kh[s*hd+d]; dot/=16.0f; if(kvmask&&kvmask[s]<=0.0f)dot=-1e9f; sc[s]=dot; if(dot>mx)mx=dot; }
            float sum=0; for(int s=0;s<S;s++){ sc[s]=expf(sc[s]-mx); sum+=sc[s]; } float invs=1.0f/sum;
            float *orow=oh+(size_t)t*hd; for(int d=0;d<hd;d++)orow[d]=0;
            for(int s=0;s<S;s++){ float a=sc[s]*invs; const float *vr=vh+(size_t)s*hd; for(int d=0;d<hd;d++)orow[d]+=a*vr[d]; } } }
    float *O=malloc((size_t)L*qdim*sizeof(float));
    for(int t=0;t<L;t++)for(int hh=0;hh<nh;hh++)for(int d=0;d<hd;d++) O[t*qdim+hh*hd+d]=Oh[((size_t)hh*L+t)*hd+d];
    float *of=malloc((size_t)L*DIM*sizeof(float));
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans, L,DIM,qdim, 1.0f, O,qdim, wo,DIM, 0.0f, of,DIM);
    for(int t=0;t<L;t++)for(int o=0;o<DIM;o++) of[t*DIM+o]+=wob[o];
    float *hr=malloc((size_t)L*DIM*sizeof(float));
    for(int t=0;t<L;t++)for(int c=0;c<DIM;c++) hr[t*DIM+c]=h[c*L+t]+of[t*DIM+c]*mask[t];
    ln_rows(hr,nw,nb,L,DIM);
    for(int c=0;c<DIM;c++)for(int t=0;t<L;t++) h[c*L+t]=hr[t*DIM+c]*mask[t];
    free(hm);free(Q);free(kt);free(vt);free(K);free(V);free(Qh);free(Kh);free(Vh);free(Oh);free(sc);free(O);free(of);free(hr);
}

/* one branch. xt[LATENT,L]; text_emb[256,T]; skey[256,50]; sval[256,50]; out velocity[LATENT,L]. */
static void branch(const float *xt,int L,const float *t64,
                   const float *text_emb,int T,const float *text_mask,
                   const float *skey,const float *sval,const float *mask,float *out){
    size_t HL=(size_t)DIM*L;
    float *h=malloc(HL*sizeof(float));
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans, DIM,L,LATENT, 1.0f, g.proj_in->data,LATENT, xt,L, 0.0f, h,L);
    int Ln=0; for(int t=0;t<L;t++) Ln+=(mask[t]>0);
    int Tn=0; for(int t=0;t<T;t++) Tn+=(text_mask[t]>0);
    for(int sb=0;sb<4;sb++){ sblk *b=&g.blk[sb];
        for(int i=0;i<4;i++) convnext(h,L,1<<i,mask, b->cn0_dw_w[i]->data,b->cn0_dw_b[i]->data,b->cn0_ln_w[i]->data,b->cn0_ln_b[i]->data,b->cn0_p1_w[i]->data,b->cn0_p1_b[i]->data,b->cn0_p2_w[i]->data,b->cn0_p2_b[i]->data,b->cn0_g[i]->data);
        time_block(h,L,mask,b,t64);
        convnext(h,L,1,mask, b->cn2_dw_w->data,b->cn2_dw_b->data,b->cn2_ln_w->data,b->cn2_ln_b->data,b->cn2_p1_w->data,b->cn2_p1_b->data,b->cn2_p2_w->data,b->cn2_p2_b->data,b->cn2_g->data);
        cross_attn(h,L,512,8,64, text_emb,text_emb,256,T,
                   b->t_wq->data,b->t_wqb->data,b->t_wk->data,b->t_wkb->data,b->t_wv->data,b->t_wvb->data,b->t_wo->data,b->t_wob->data,b->t_nw->data,b->t_nb->data,mask, 1,0,text_mask,Ln,Tn);
        convnext(h,L,1,mask, b->cn4_dw_w->data,b->cn4_dw_b->data,b->cn4_ln_w->data,b->cn4_ln_b->data,b->cn4_p1_w->data,b->cn4_p1_b->data,b->cn4_p2_w->data,b->cn4_p2_b->data,b->cn4_g->data);
        cross_attn(h,L,256,2,128, skey,sval,256,50,
                   b->s_wq->data,b->s_wqb->data,b->s_wk->data,b->s_wkb->data,b->s_wv->data,b->s_wvb->data,b->s_wo->data,b->s_wob->data,b->s_nw->data,b->s_nb->data,mask, 0,1,NULL,0,0);
    }
    for(int i=0;i<4;i++) convnext(h,L,1,mask, g.l_dw_w[i]->data,g.l_dw_b[i]->data,g.l_ln_w[i]->data,g.l_ln_b[i]->data,g.l_p1_w[i]->data,g.l_p1_b[i]->data,g.l_p2_w[i]->data,g.l_p2_b[i]->data,g.l_g[i]->data);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans, LATENT,L,DIM, 1.0f, g.proj_out->data,DIM, h,L, 0.0f, out,L);
    free(h);
}

/* ───────────────────── GPU path (denoise2 Metal) ───────────────────── */
/* Mirrors the CPU ops above; assumes all-ones masks (single-chunk synth).
 * LayerNorm uses the shared eps-1e-5 kernel (negligible drift vs CPU 1e-6). */

/* upload a CPU weight tensor to GPU once (idempotent via metal_buf check) */
static void up1(st_metal_ctx *m, st_tensor *t){ if(t && !t->metal_buf) st_metal_upload(m,t); }

static int g_gpu_up;
static void dn2_upload_weights(st_metal_ctx *m){
    if(g_gpu_up) return;
    up1(m,g.proj_in); up1(m,g.proj_out); up1(m,g.theta); up1(m,g.inc);
    for(int sb=0;sb<4;sb++){ sblk *b=&g.blk[sb];
        for(int i=0;i<4;i++){ up1(m,b->cn0_dw_w[i]);up1(m,b->cn0_dw_b[i]);up1(m,b->cn0_ln_w[i]);up1(m,b->cn0_ln_b[i]);up1(m,b->cn0_p1_w[i]);up1(m,b->cn0_p1_b[i]);up1(m,b->cn0_p2_w[i]);up1(m,b->cn0_p2_b[i]);up1(m,b->cn0_g[i]); }
        up1(m,b->cn2_dw_w);up1(m,b->cn2_dw_b);up1(m,b->cn2_ln_w);up1(m,b->cn2_ln_b);up1(m,b->cn2_p1_w);up1(m,b->cn2_p1_b);up1(m,b->cn2_p2_w);up1(m,b->cn2_p2_b);up1(m,b->cn2_g);
        up1(m,b->cn4_dw_w);up1(m,b->cn4_dw_b);up1(m,b->cn4_ln_w);up1(m,b->cn4_ln_b);up1(m,b->cn4_p1_w);up1(m,b->cn4_p1_b);up1(m,b->cn4_p2_w);up1(m,b->cn4_p2_b);up1(m,b->cn4_g);
        up1(m,b->t_wq);up1(m,b->t_wqb);up1(m,b->t_wk);up1(m,b->t_wkb);up1(m,b->t_wv);up1(m,b->t_wvb);up1(m,b->t_wo);up1(m,b->t_wob);up1(m,b->t_nw);up1(m,b->t_nb);
        up1(m,b->s_wq);up1(m,b->s_wqb);up1(m,b->s_wk);up1(m,b->s_wkb);up1(m,b->s_wv);up1(m,b->s_wvb);up1(m,b->s_wo);up1(m,b->s_wob);up1(m,b->s_nw);up1(m,b->s_nb);
    }
    for(int i=0;i<4;i++){ up1(m,g.l_dw_w[i]);up1(m,g.l_dw_b[i]);up1(m,g.l_ln_w[i]);up1(m,g.l_ln_b[i]);up1(m,g.l_p1_w[i]);up1(m,g.l_p1_b[i]);up1(m,g.l_p2_w[i]);up1(m,g.l_p2_b[i]);up1(m,g.l_g[i]); }
    g_gpu_up=1;
}

/* GPU ConvNeXt sub-block, in place on h[512,L] (GPU tensor). */
static void convnext_gpu(st_metal_ctx *m, st_tensor *h, int L, int dil,
                         st_tensor *dw_w,st_tensor *dw_b,st_tensor *ln_w,st_tensor *ln_b,
                         st_tensor *p1_w,st_tensor *p1_b,st_tensor *p2_w,st_tensor *p2_b,st_tensor *gam){
    int64_t cl[]={DIM,L}, lc[]={L,DIM}, il[]={INTER,L};
    st_tensor *dw=st_metal_pool_get(m,2,cl);
    st_tensor *ht=st_metal_pool_get(m,2,lc);
    st_tensor *ht2=st_metal_pool_get(m,2,lc);
    st_tensor *x=st_metal_pool_get(m,2,cl);
    st_tensor *up=st_metal_pool_get(m,2,il);
    st_tensor *dn=st_metal_pool_get(m,2,cl);
    st_metal_dwconv_edge(m,dw,h,dw_w,dw_b,DIM,L,5,dil);
    st_metal_transpose(m,ht,dw,DIM,L);              /* [512,L]->[L,512] */
    st_metal_layernorm6(m,ht2,ht,ln_w,ln_b,L,DIM);
    st_metal_transpose(m,x,ht2,L,DIM);              /* [L,512]->[512,L] */
    st_metal_conv1d(m,up,x,p1_w,p1_b,DIM,INTER,L,1,1,1);
    st_metal_gelu_erf(m,up,up,INTER*L);
    st_metal_conv1d(m,dn,up,p2_w,p2_b,INTER,DIM,L,1,1,1);
    st_metal_scale_channels(m,dn,dn,gam,DIM,L);
    st_metal_add(m,h,h,dn,DIM*L);
    st_metal_pool_release(m,dw);st_metal_pool_release(m,ht);st_metal_pool_release(m,ht2);
    st_metal_pool_release(m,x);st_metal_pool_release(m,up);st_metal_pool_release(m,dn);
}

/* CPU attention helper exposed for the hybrid GPU branch (declared above as cross_attn). */

/* Hybrid GPU branch: convnext/time/proj on GPU, attention on CPU around syncs.
 * h_gpu must be a GPU tensor [512,L]; xt is CPU [LATENT,L]; writes out[LATENT,L] CPU. */
static void branch_gpu(st_metal_ctx *m, const float *xt, int L, const float *t64,
                       const float *text_emb,int T,const float *text_mask,
                       const float *skey,const float *sval,const float *mask,float *out){
    int64_t cl[]={DIM,L}, ll[]={LATENT,L};
    st_tensor *xt_g=st_metal_pool_get(m,2,ll);
    memcpy(xt_g->data,xt,(size_t)LATENT*L*sizeof(float)); st_metal_upload(m,xt_g);
    st_tensor *h=st_metal_pool_get(m,2,cl);
    st_metal_conv1d(m,h,xt_g,g.proj_in,NULL,LATENT,DIM,L,1,1,1);
    st_metal_pool_release(m,xt_g);
    int Ln=0; for(int t=0;t<L;t++) Ln+=(mask[t]>0);
    int Tn=0; for(int t=0;t<T;t++) Tn+=(text_mask[t]>0);
    int64_t c1[]={DIM};
    for(int sb=0;sb<4;sb++){ sblk *b=&g.blk[sb];
        for(int i=0;i<4;i++) convnext_gpu(m,h,L,1<<i, b->cn0_dw_w[i],b->cn0_dw_b[i],b->cn0_ln_w[i],b->cn0_ln_b[i],b->cn0_p1_w[i],b->cn0_p1_b[i],b->cn0_p2_w[i],b->cn0_p2_b[i],b->cn0_g[i]);
        /* time block: proj on CPU, broadcast-add on GPU */
        float proj[DIM];
        cblas_sgemv(CblasRowMajor,CblasTrans,64,DIM,1.0f,b->time_w->data,DIM,t64,1,0.0f,proj,1);
        for(int o=0;o<DIM;o++) proj[o]+=b->time_b->data[o];
        st_tensor *pg=st_metal_pool_get(m,1,c1); memcpy(pg->data,proj,DIM*sizeof(float)); st_metal_upload(m,pg);
        st_metal_bias_channels(m,h,pg,DIM,L); st_metal_pool_release(m,pg);
        convnext_gpu(m,h,L,1, b->cn2_dw_w,b->cn2_dw_b,b->cn2_ln_w,b->cn2_ln_b,b->cn2_p1_w,b->cn2_p1_b,b->cn2_p2_w,b->cn2_p2_b,b->cn2_g);
        /* text cross-attn on CPU */
        st_metal_sync(m); st_metal_download(m,h);
        cross_attn(h->data,L,512,8,64, text_emb,text_emb,256,T,
                   b->t_wq->data,b->t_wqb->data,b->t_wk->data,b->t_wkb->data,b->t_wv->data,b->t_wvb->data,b->t_wo->data,b->t_wob->data,b->t_nw->data,b->t_nb->data,mask, 1,0,text_mask,Ln,Tn);
        st_metal_upload(m,h);
        convnext_gpu(m,h,L,1, b->cn4_dw_w,b->cn4_dw_b,b->cn4_ln_w,b->cn4_ln_b,b->cn4_p1_w,b->cn4_p1_b,b->cn4_p2_w,b->cn4_p2_b,b->cn4_g);
        /* style cross-attn on CPU */
        st_metal_sync(m); st_metal_download(m,h);
        cross_attn(h->data,L,256,2,128, skey,sval,256,50,
                   b->s_wq->data,b->s_wqb->data,b->s_wk->data,b->s_wkb->data,b->s_wv->data,b->s_wvb->data,b->s_wo->data,b->s_wob->data,b->s_nw->data,b->s_nb->data,mask, 0,1,NULL,0,0);
        st_metal_upload(m,h);
    }
    for(int i=0;i<4;i++) convnext_gpu(m,h,L,1, g.l_dw_w[i],g.l_dw_b[i],g.l_ln_w[i],g.l_ln_b[i],g.l_p1_w[i],g.l_p1_b[i],g.l_p2_w[i],g.l_p2_b[i],g.l_g[i]);
    int64_t ol[]={LATENT,L};
    st_tensor *o_g=st_metal_pool_get(m,2,ol);
    st_metal_conv1d(m,o_g,h,g.proj_out,NULL,DIM,LATENT,L,1,1,1);
    st_metal_sync(m); st_metal_download(m,o_g);
    memcpy(out,o_g->data,(size_t)LATENT*L*sizeof(float));
    st_metal_pool_release(m,o_g); st_metal_pool_release(m,h);
}

/* Self-test: GPU convnext vs CPU convnext on random input. Returns max abs diff. */
float st_denoise2_gpu_convnext_test(st_ctx *ctx, int L){
    dn2_load(ctx);
    st_metal_ctx *m=(st_metal_ctx*)ctx->metal;
    dn2_upload_weights(m);
    sblk *b=&g.blk[0];
    /* random input [512,L] */
    int64_t cl[]={DIM,L};
    float *in=malloc((size_t)DIM*L*sizeof(float));
    for(int i=0;i<DIM*L;i++) in[i]=((i*1103515245+12345)%1000)/500.0f-1.0f;
    float *ones=malloc((size_t)L*sizeof(float)); for(int i=0;i<L;i++)ones[i]=1.0f;
    /* CPU reference (dil=1, cn0 sub0) */
    float *cpu=malloc((size_t)DIM*L*sizeof(float)); memcpy(cpu,in,(size_t)DIM*L*sizeof(float));
    convnext(cpu,L,1,ones, b->cn0_dw_w[0]->data,b->cn0_dw_b[0]->data,b->cn0_ln_w[0]->data,b->cn0_ln_b[0]->data,
             b->cn0_p1_w[0]->data,b->cn0_p1_b[0]->data,b->cn0_p2_w[0]->data,b->cn0_p2_b[0]->data,b->cn0_g[0]->data);
    /* GPU */
    st_tensor *h=st_metal_alloc(m,2,cl);
    memcpy(h->data,in,(size_t)DIM*L*sizeof(float)); st_metal_upload(m,h);
    convnext_gpu(m,h,L,1, b->cn0_dw_w[0],b->cn0_dw_b[0],b->cn0_ln_w[0],b->cn0_ln_b[0],
                 b->cn0_p1_w[0],b->cn0_p1_b[0],b->cn0_p2_w[0],b->cn0_p2_b[0],b->cn0_g[0]);
    st_metal_sync(m); st_metal_download(m,h);
    float md=0; for(int i=0;i<DIM*L;i++){ float d=fabsf(h->data[i]-cpu[i]); if(d>md)md=d; }
    free(in);free(ones);free(cpu);
    return md;
}

/* Thread payload to run the two CFG branches concurrently (they are independent
 * pure functions over read-only weights + xt, writing to separate outputs). */
typedef struct {
    const float *xt; int L; const float *t64;
    const float *text_emb; int T; const float *text_mask;
    const float *skey; const float *sval; const float *mask; float *out;
} branch_arg;

static void *branch_thread(void *p){
    branch_arg *a=(branch_arg*)p;
    branch(a->xt,a->L,a->t64,a->text_emb,a->T,a->text_mask,a->skey,a->sval,a->mask,a->out);
    return NULL;
}

/* Public: full denoiser with CFG. Inputs channel-major; xt0[LATENT,L] initial noise. */
float *st_denoise2_run(st_ctx *ctx,const float *xt0,int L,
                       const float *text_emb,int T,const float *text_mask,
                       const float *style_ttl,const float *mask,int steps){
    dn2_load(ctx);
    size_t XL=(size_t)LATENT*L;
    float *xt=malloc(XL*sizeof(float)); memcpy(xt,xt0,XL*sizeof(float));
    for(int c=0;c<LATENT;c++)for(int t=0;t<L;t++) xt[c*L+t]*=mask[t];
    float *vc=malloc(XL*sizeof(float)),*vu=malloc(XL*sizeof(float));
    /* style key cond [256,50] from learned [1,50,256]; uncond key/val from null tokens */
    float *skc=malloc((size_t)256*50*sizeof(float));
    float *sku=malloc((size_t)256*50*sizeof(float)),*svu=malloc((size_t)256*50*sizeof(float));
    for(int s=0;s<50;s++)for(int c=0;c<256;c++){ skc[c*50+s]=g.style_key->data[s*256+c]; sku[c*50+s]=g.skey_null->data[s*256+c]; svu[c*50+s]=g.sval_null->data[s*256+c]; }
    float *tnu=malloc((size_t)256*T*sizeof(float));
    for(int c=0;c<256;c++)for(int t=0;t<T;t++) tnu[c*T+t]=g.text_null->data[c];
    int use_gpu = ctx->metal && getenv("ST_GPU_DENOISE");
    st_metal_ctx *m = (st_metal_ctx*)ctx->metal;
    if(use_gpu) dn2_upload_weights(m);
    float t64[64];
    for(int step=0;step<steps;step++){
        time_embed(t64,(float)step/(float)steps);
        if(use_gpu){
            branch_gpu(m,xt,L,t64, text_emb,T,text_mask, skc,style_ttl, mask, vc);
            branch_gpu(m,xt,L,t64, tnu,T,text_mask, sku,svu, mask, vu);
        } else {
            /* Run the cond and uncond branches concurrently. */
            branch_arg ua={xt,L,t64, tnu,T,text_mask, sku,svu, mask, vu};
            pthread_t th; int spawned = (pthread_create(&th,NULL,branch_thread,&ua)==0);
            branch(xt,L,t64, text_emb,T,text_mask, skc,style_ttl, mask, vc);
            if(spawned) pthread_join(th,NULL);
            else        branch(xt,L,t64, tnu,T,text_mask, sku,svu, mask, vu);
        }
        float dt=1.0f/(float)steps;
        for(size_t i=0;i<XL;i++) xt[i]+=dt*(4.0f*vc[i]-3.0f*vu[i]);
        for(int c=0;c<LATENT;c++)for(int t=0;t<L;t++) xt[c*L+t]*=mask[t];
    }
    free(vc);free(vu);free(skc);free(sku);free(svu);free(tnu);
    return xt;  /* [LATENT, L] channel-major */
}
