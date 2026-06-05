import onnx,os,numpy as np,json
import onnx.numpy_helper as nh
from scipy.special import erf
M=onnx.load(os.path.expanduser('~/.cache/supertonic3/onnx/vector_estimator.onnx'))
I={w.name:nh.to_array(w) for w in M.graph.initializer}
VF='vector_estimator.tts.ttl.vector_field'
TIME_MM=["onnx::MatMul_3384","onnx::MatMul_3429","onnx::MatMul_3474","onnx::MatMul_3519"]
SA_WQ=["onnx::MatMul_3390","onnx::MatMul_3435","onnx::MatMul_3480","onnx::MatMul_3525"]
SA_WK=["onnx::MatMul_3391","onnx::MatMul_3436","onnx::MatMul_3481","onnx::MatMul_3526"]
SA_WV=["onnx::MatMul_3392","onnx::MatMul_3437","onnx::MatMul_3482","onnx::MatMul_3527"]
SA_WO=["onnx::MatMul_3399","onnx::MatMul_3444","onnx::MatMul_3489","onnx::MatMul_3534"]
CA_WQ=["onnx::MatMul_3405","onnx::MatMul_3450","onnx::MatMul_3495","onnx::MatMul_3540"]
CA_WK=["onnx::MatMul_3406","onnx::MatMul_3451","onnx::MatMul_3496","onnx::MatMul_3541"]
CA_WV=["onnx::MatMul_3407","onnx::MatMul_3452","onnx::MatMul_3497","onnx::MatMul_3542"]
CA_WO=["onnx::MatMul_3408","onnx::MatMul_3453","onnx::MatMul_3498","onnx::MatMul_3543"]
SA_BLK=[3,9,15,21];CA_BLK=[5,11,17,23];TIME_BLK=[1,7,13,19]
gelu=lambda x:x*0.5*(1+erf(x/np.sqrt(2)))
def LN(x,w,b,eps=1e-6):
    m=x.mean(-1,keepdims=True);v=x.var(-1,keepdims=True);return (x-m)/np.sqrt(v+eps)*w+b
def cn(h,pfx,mask,dil):
    res=h*mask;hh=h*mask
    dw=I[f'{pfx}.dwconv.weight'];db=I[f'{pfx}.dwconv.bias'];K=dw.shape[2];pad=dil*(K//2);L=hh.shape[2]
    hp=np.pad(hh,((0,0),(0,0),(pad,pad)),mode='edge');out=np.zeros_like(hh)
    for k in range(K):out+=hp[:,:,k*dil:k*dil+L]*dw[:,0,k][None,:,None]
    out+=db[None,:,None]
    x=out.transpose(0,2,1);x=LN(x,I[f'{pfx}.norm.norm.weight'],I[f'{pfx}.norm.norm.bias']);x=x.transpose(0,2,1)
    w1=I[f'{pfx}.pwconv1.weight'][:,:,0];b1=I[f'{pfx}.pwconv1.bias']
    x=np.einsum('oc,bcl->bol',w1,x)+b1[None,:,None];x=gelu(x)
    w2=I[f'{pfx}.pwconv2.weight'][:,:,0];b2=I[f'{pfx}.pwconv2.bias']
    x=np.einsum('oc,bcl->bol',w2,x)+b2[None,:,None]
    x=x*I[f'{pfx}.gamma'];x=res+x;return x*mask
def cn_stack(h,blk,n,mask):
    for i in range(n): h=cn(h,f'{VF}.main_blocks.{blk}.convnext.{i}',mask,2**i)
    return h
def time_embed(t):
    freq=np.exp(-np.log(10000)*np.arange(32)/31.0);ang=t*1000.0*freq
    s=np.concatenate([np.sin(ang),np.cos(ang)])
    g=s@I[f'{VF}.time_encoder.mlp.0.linear.weight'].T+I[f'{VF}.time_encoder.mlp.0.linear.bias']
    x=g*np.tanh(np.log1p(np.exp(g)))  # Mish
    return x@I[f'{VF}.time_encoder.mlp.2.linear.weight'].T+I[f'{VF}.time_encoder.mlp.2.linear.bias']
def time_block(h,sb,te,mask):
    tp=te@I[TIME_MM[sb]]+I[f'{VF}.main_blocks.{TIME_BLK[sb]}.linear.linear.bias']
    return (h+tp[None,:,None])*mask

def rope(x,theta,inc,seqlen):
    # x:[B,nh,S,hd]; angle=(seq/seqlen)*theta ; rotate-half
    B,H,S,D=x.shape; half=D//2
    pos=inc[:S].astype(np.float64)/float(seqlen)
    ang=pos[:,None]*theta[None,:]
    cos=np.cos(ang)[None,None];sin=np.sin(ang)[None,None]
    x1=x[...,:half];x2=x[...,half:]
    return np.concatenate([x1*cos-x2*sin, x2*cos+x1*sin],axis=-1)

def text_xattn(h,sb,text_kv,mask,text_mask):
    # h:[B,512,L]; Q from h; K,V from text_kv:[B,256,T]
    B,C,L=h.shape; hm=(h*mask).transpose(0,2,1)  # [B,L,512]
    Q=hm@I[SA_WQ[sb]]+I[f'{VF}.main_blocks.{SA_BLK[sb]}.attn.W_query.linear.bias']  # [B,L,512]
    tk=text_kv.transpose(0,2,1)  # [B,T,256]
    K=tk@I[SA_WK[sb]]+I[f'{VF}.main_blocks.{SA_BLK[sb]}.attn.W_key.linear.bias']    # [B,T,512]
    Vv=tk@I[SA_WV[sb]]+I[f'{VF}.main_blocks.{SA_BLK[sb]}.attn.W_value.linear.bias'] # [B,T,512]
    nh=8;hd=64;T=K.shape[1]
    Qh=Q.reshape(B,L,nh,hd).transpose(0,2,1,3);Kh=K.reshape(B,T,nh,hd).transpose(0,2,1,3);Vh=Vv.reshape(B,T,nh,hd).transpose(0,2,1,3)
    theta=I[f'{VF}.main_blocks.3.attn.theta'].reshape(-1);inc=I[f'{VF}.main_blocks.3.attn.increments'].reshape(-1)
    Lq=int(round(mask.sum())); Tk=int(round(text_mask.sum()))
    Qh=rope(Qh,theta,inc,Lq);Kh=rope(Kh,theta,inc,Tk)
    sc=np.einsum('bhid,bhjd->bhij',Qh,Kh)/16.0
    tmask=text_mask.reshape(B if text_mask.shape[0]==B else 1,1,1,T)
    sc=np.where(tmask>0,sc,-1e9)
    sc=sc-sc.max(-1,keepdims=True);e=np.exp(sc);a=e/e.sum(-1,keepdims=True)
    o=np.einsum('bhij,bhjd->bhid',a,Vh)  # [B,nh,L,hd]
    o=o.transpose(0,2,1,3).reshape(B,L,nh*hd)
    o=o@I[SA_WO[sb]]+I[f'{VF}.main_blocks.{SA_BLK[sb]}.attn.out_fc.linear.bias']  # [B,L,512]
    o=o.transpose(0,2,1)*mask  # [B,512,L]
    h2=h+o
    # post-norm
    x=h2.transpose(0,2,1);x=LN(x,I[f'{VF}.main_blocks.{SA_BLK[sb]}.norm.norm.weight'],I[f'{VF}.main_blocks.{SA_BLK[sb]}.norm.norm.bias']);x=x.transpose(0,2,1)
    return x*mask

STYLE_KEY=I['/vector_estimator/Expand_output_0']  # baked learned style key [1,50,256]
def style_xattn(h,sb,style_v,mask):
    # h:[B,512,L]; Q from h(512->256); K from learned style_key->tanh; V from style_ttl
    B,C,L=h.shape; hm=(h*mask).transpose(0,2,1)
    Q=hm@I[CA_WQ[sb]]+I[f'{VF}.main_blocks.{CA_BLK[sb]}.attention.W_query.linear.bias']  # [B,L,256]
    sk=np.repeat(STYLE_KEY,B,axis=0); sv=style_v  # K:[B,50,256], V:[B,50,256]
    K=sk@I[CA_WK[sb]]+I[f'{VF}.main_blocks.{CA_BLK[sb]}.attention.W_key.linear.bias']
    K=np.tanh(K)
    Vv=sv@I[CA_WV[sb]]+I[f'{VF}.main_blocks.{CA_BLK[sb]}.attention.W_value.linear.bias']
    nh=2;hd=128;S=K.shape[1]
    Qh=Q.reshape(B,L,nh,hd).transpose(0,2,1,3);Kh=K.reshape(B,S,nh,hd).transpose(0,2,1,3);Vh=Vv.reshape(B,S,nh,hd).transpose(0,2,1,3)
    sc=np.einsum('bhid,bhjd->bhij',Qh,Kh)/16.0
    sc=sc-sc.max(-1,keepdims=True);e=np.exp(sc);a=e/e.sum(-1,keepdims=True)
    o=np.einsum('bhij,bhjd->bhid',a,Vh).transpose(0,2,1,3).reshape(B,L,nh*hd)
    o=o@I[CA_WO[sb]]+I[f'{VF}.main_blocks.{CA_BLK[sb]}.attention.out_fc.linear.bias']  # [B,L,512]
    o=o.transpose(0,2,1)*mask
    h2=h+o
    x=h2.transpose(0,2,1);x=LN(x,I[f'{VF}.main_blocks.{CA_BLK[sb]}.norm.norm.weight'],I[f'{VF}.main_blocks.{CA_BLK[sb]}.norm.norm.bias']);x=x.transpose(0,2,1)
    return x*mask

def run_cond():
    ve_in=np.load('test_refs/ve_input.npy');mask=np.load('test_refs/ve_latent_mask.npy')
    te_emb=np.load('test_refs/te_output.npy');tm=np.load('test_refs/dp_text_mask.npy')
    with open(os.path.expanduser('~/.cache/supertonic3/voice_styles/M1.json')) as f:sd=json.load(f)
    style=np.array(sd['style_ttl']['data'],np.float32);style=style.reshape(1,*style.shape) if style.ndim==2 else style
    w=I[f'{VF}.proj_in.net.weight'][:,:,0];h=np.einsum('oc,bcl->bol',w,ve_in)
    te=time_embed(0.0)
    h=cn_stack(h,0,4,mask)
    print('blk0:',np.abs(h-np.load("/tmp/ckpt/blk0.npy")[:1]).max())
    h=time_block(h,0,te,mask)
    print('blk1:',np.abs(h-np.load("/tmp/ckpt/blk1_time.npy")[:1]).max())
    h=cn_stack(h,2,1,mask)
    h=text_xattn(h,0,te_emb,mask,tm)
    print('blk3:',np.abs(h-np.load("/tmp/ckpt/blk3_text.npy")[:1]).max())
    h=cn_stack(h,4,1,mask)
    style_k=np.transpose(style,(0,2,1)) if style.shape[1]==50 else style  # style_ttl [1,50,256]->need [B,256,50]
    # style_k/style_v come from style_ttl: K and V both from style_ttl (Concat_6/Concat_7). style is [1,50,256]; transpose to [1,256,50]
    h=style_xattn(h,0,style,mask)  # style is [1,50,256]
    print('blk5:',np.abs(h-np.load("/tmp/ckpt/blk5_style.npy")[:1]).max())
run_cond()

# ---- full forward with CFG ----
def cn_block(h,blk,mask):  # single or multi convnext per main_block
    # main_blocks.{blk}.convnext.{i}; count subs
    n=0
    while f'{VF}.main_blocks.{blk}.convnext.{n}.dwconv.weight' in I: n+=1
    for i in range(n): h=cn(h,f'{VF}.main_blocks.{blk}.convnext.{i}',mask,2**i if n>1 else 1)
    return h

def last_cn(h,mask):
    for i in range(4): h=cn(h,f'{VF}.last_convnext.convnext.{i}',mask,1)
    return h

def forward_branch(ve_in, te_emb, style_v, mask, tm, t):
    w=I[f'{VF}.proj_in.net.weight'][:,:,0]; h=np.einsum('oc,bcl->bol',w,ve_in)
    te=time_embed(t)
    for sb in range(4):
        h=cn_block(h,sb*6+0,mask)
        h=time_block(h,sb,te,mask)
        h=cn_block(h,sb*6+2,mask)
        h=text_xattn(h,sb,te_emb,mask,tm)
        h=cn_block(h,sb*6+4,mask)
        h=style_xattn(h,sb,style_v,mask)
    h=last_cn(h,mask)
    w=I[f'{VF}.proj_out.net.weight'][:,:,0]
    return np.einsum('oc,bcl->bol',w,h)  # [B,144,L]

def full(ve_in,te_emb,style,mask,tm,cur=0.0,tot=8.0):
    # cond
    vc=forward_branch(ve_in,te_emb,style,mask,tm,cur/tot)
    # uncond: text=special broadcast; style V=style_value_special_token; style K handled inside (need null K)
    T=te_emb.shape[2]
    tnull=np.repeat(I['vector_estimator.tts.ttl.uncond_masker.text_special_token'],T,axis=2)  # [1,256,T]
    svnull=I['vector_estimator.tts.ttl.uncond_masker.style_value_special_token']  # [1,50,256]
    vu=forward_branch_uncond(ve_in,tnull,svnull,mask,tm,cur/tot)
    vel=4.0*vc-3.0*vu
    return (ve_in+(1.0/tot)*vel)*mask

STYLE_KEY_NULL=I['vector_estimator.tts.ttl.uncond_masker.style_key_special_token']
def forward_branch_uncond(ve_in,te_emb,style_v,mask,tm,t):
    # same as forward_branch but style K uses null token
    global STYLE_KEY
    save=STYLE_KEY; STYLE_KEY=STYLE_KEY_NULL
    try: r=forward_branch(ve_in,te_emb,style_v,mask,tm,t)
    finally: STYLE_KEY=save
    return r

def run_full():
    ve_in=np.load('test_refs/ve_input.npy');mask=np.load('test_refs/ve_latent_mask.npy')
    te_emb=np.load('test_refs/te_output.npy');tm=np.load('test_refs/dp_text_mask.npy')
    with open(os.path.expanduser('~/.cache/supertonic3/voice_styles/M1.json')) as f:sd=json.load(f)
    style=np.array(sd['style_ttl']['data'],np.float32);style=style.reshape(1,*style.shape) if style.ndim==2 else style
    out=full(ve_in,te_emb,style,mask,tm,0.0,8.0)
    ref=np.load('test_refs/ve_output.npy')
    print('FINAL denoised match:',np.allclose(out,ref,atol=2e-3),'maxdiff',np.abs(out-ref).max())
run_full()
