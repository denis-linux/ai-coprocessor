#!/usr/bin/env python3
"""CPU experiment: FP32 vs ternary-weight MLP with AVX2 and zero-block skipping.
Requirements: Python 3, numpy, torch, scikit-learn, GCC (AVX2+FMA x86-64).
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 ternary_step_bench.py
"""
import ctypes as C, json, os, platform, statistics, subprocess, tempfile, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SOURCE=r'''
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
static inline float sumf(__m256 x){float v[8];_mm256_storeu_ps(v,x);float s=0;for(int i=0;i<8;i++)s+=v[i];return s;}
static inline int sumi(__m256i x){int v[8];_mm256_storeu_si256((__m256i*)v,x);int s=0;for(int i=0;i<8;i++)s+=v[i];return s;}
static inline __m256i dot32(__m256i acc,const uint8_t*x,const int8_t*w){
 __m256i a=_mm256_loadu_si256((const __m256i*)x),b=_mm256_loadu_si256((const __m256i*)w);
 return _mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_maddubs_epi16(a,b),_mm256_set1_epi16(1)));
}
static void fp(const float*x,const float*w,const float*b,float*y,int ni,int no){
 for(int j=0;j<no;j++){__m256 acc=_mm256_setzero_ps();const float*r=w+(size_t)j*ni;
 for(int i=0;i<ni;i+=8)acc=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(r+i),acc);
 y[j]=sumf(acc)+b[j];}}
// -1: skip a zero block; 0: wait until input is ready; +1: execute.
// This sequential implementation receives ready inputs, so wait is not exercised.
static int step_state(const uint8_t*x,int ready){if(!ready)return 0;__m256i v=_mm256_loadu_si256((const __m256i*)x);return _mm256_testz_si256(v,v)?-1:1;}
static int quant(const float*x,uint8_t*q,int*active,int ni,float*scale,int plan){
 float mx=0;for(int i=0;i<ni;i++)if(x[i]>mx)mx=x[i];*scale=mx>0?mx/255.0f:1.0f;
 for(int i=0;i<ni;i++){int v=(int)nearbyintf(x[i]/ *scale);q[i]=(uint8_t)(v<0?0:v>255?255:v);}
 if(!plan)return ni/32;int n=0;for(int i=0;i<ni;i+=32)if(step_state(q+i,1)==1)active[n++]=i;return n;}
static void tri(const uint8_t*x,const int8_t*w,const float*s,const float*b,float*y,int ni,int no,float as,const int*active,int n,int skip){
 for(int j=0;j<no;j++){__m256i acc=_mm256_setzero_si256();const int8_t*r=w+(size_t)j*ni;
 if(skip){for(int k=0;k<n;k++){int i=active[k];acc=dot32(acc,x+i,r+i);}}
 else {for(int i=0;i<ni;i+=32)acc=dot32(acc,x+i,r+i);}
 y[j]=((float)sumi(acc)*as)*s[j]+b[j];}}
static void relu(float*x,int n){for(int i=0;i<n;i++)if(x[i]<0)x[i]=0;}
void run_fp(const float*x,int n,int repeat,const float*w1,const float*b1,const float*w2,const float*b2,const float*w3,const float*b3,float*out){
 float h1[256],h2[128];for(int r=0;r<repeat;r++)for(int k=0;k<n;k++){fp(x+k*64,w1,b1,h1,64,256);relu(h1,256);fp(h1,w2,b2,h2,256,128);relu(h2,128);fp(h2,w3,b3,out+k*10,128,10);}}
long long run_tri(const float*x,int n,int repeat,const int8_t*w1,const float*s1,const float*b1,const int8_t*w2,const float*s2,const float*b2,const int8_t*w3,const float*s3,const float*b3,float*out,int skip){
 float h1[256],h2[128],as;uint8_t q[256];int active[8];long long omitted=0;
 for(int r=0;r<repeat;r++)for(int k=0;k<n;k++){
 int na=quant(x+k*64,q,active,64,&as,skip);omitted+=(2-na)*256;tri(q,w1,s1,b1,h1,64,256,as,active,na,skip);relu(h1,256);
 na=quant(h1,q,active,256,&as,skip);omitted+=(8-na)*128;tri(q,w2,s2,b2,h2,256,128,as,active,na,skip);relu(h2,128);
 na=quant(h2,q,active,128,&as,skip);omitted+=(4-na)*10;tri(q,w3,s3,b3,out+k*10,128,10,as,active,na,skip);}
 return omitted;}
void large_fp(const float*x,const float*w,const float*b,float*y,int ni,int no,int repeat){for(int r=0;r<repeat;r++)fp(x,w,b,y,ni,no);}
void large_tri(const uint8_t*x,const int8_t*w,const float*s,const float*b,float*y,int ni,int no,int repeat,int skip){int active[ni/32],n=0;for(int i=0;i<ni;i+=32)if(step_state(x+i,1)==1)active[n++]=i;for(int r=0;r<repeat;r++)tri(x,w,s,b,y,ni,no,1.0f,active,n,skip);}
'''

def ternary(w):
    with torch.no_grad():
        mask=w.abs()>=0.7*w.abs().mean(dim=1,keepdim=True)
        q=w.sign()*mask
        s=(w.abs()*mask).sum(dim=1,keepdim=True)/mask.sum(dim=1,keepdim=True).clamp(min=1)
    return q,s

def fake_act(x):
    with torch.no_grad():
        s=x.amax(dim=1,keepdim=True)/255
        s=torch.where(s>0,s,torch.ones_like(s))
        q=(x/s).round().clamp(0,255)*s
    return x+(q-x).detach()

class Net(nn.Module):
    def __init__(self,tri):
        super().__init__();self.layers=nn.ModuleList([nn.Linear(64,256),nn.Linear(256,128),nn.Linear(128,10)]);self.tri=tri
    def forward(self,x):
        for i,l in enumerate(self.layers):
            if self.tri:
                q,s=ternary(l.weight);w=l.weight+(q*s-l.weight).detach();x=nn.functional.linear(fake_act(x),w,l.bias)
            else:x=l(x)
            if i<2:x=x.relu()
        return x

def train(x,y,tri):
    torch.manual_seed(42);m=Net(tri);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
    gen=torch.Generator().manual_seed(123)
    for _ in range(70):
        for ids in torch.randperm(len(x),generator=gen).split(128):
            opt.zero_grad();loss=nn.functional.cross_entropy(m(x[ids]),y[ids]);loss.backward();opt.step()
    return m.eval()

def f32(x):return np.ascontiguousarray(x,dtype=np.float32)
def ptr(x):return C.c_void_p(x.ctypes.data)
def bench(fn,reps,rounds=5):
    fn(1);v=[]
    for _ in range(rounds):
        t=time.perf_counter();fn(reps);v.append((time.perf_counter()-t)/reps)
    return statistics.median(v),v


# Autotuner: exact microbenchmarks and end-to-end hybrid precision search.
import argparse, itertools
SOURCE+=r'''
static inline __m256i unpack2(const uint8_t*p){
 __m256i u=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
 __m256i z=_mm256_or_si256(_mm256_and_si256(u,_mm256_set1_epi32(3)),_mm256_slli_epi32(_mm256_and_si256(u,_mm256_set1_epi32(12)),6));
 z=_mm256_or_si256(z,_mm256_slli_epi32(_mm256_and_si256(u,_mm256_set1_epi32(48)),12));
 z=_mm256_or_si256(z,_mm256_slli_epi32(_mm256_and_si256(u,_mm256_set1_epi32(192)),18));
 return _mm256_sub_epi8(z,_mm256_set1_epi8(1));}
static void ti2(const uint8_t*x,const uint8_t*w,int32_t*y,int k,int n,int mode){int idx[k/32],nb=0,packed=mode&2;
 for(int i=0;i<k;i+=32)if(!(mode&1)||step_state(x+i,1)==1)idx[nb++]=i;
 for(int j=0;j<n;j++){__m256i a=_mm256_setzero_si256();const uint8_t*r=w+(size_t)j*(packed?k/4:k);
 for(int z=0;z<nb;z++){int i=idx[z];__m256i v=packed?unpack2(r+i/4):_mm256_loadu_si256((const __m256i*)(r+i));
 a=_mm256_add_epi32(a,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(x+i)),v),_mm256_set1_epi16(1)));}y[j]=sumi(a);}}
void kernel2(const uint8_t*x,const uint8_t*w,int32_t*y,int batch,int k,int n,int mode){for(int b=0;b<batch;b++)ti2(x+(size_t)b*k,w,y+(size_t)b*n,k,n,mode);}
static void layer2(const float*x,const float*w,const uint8_t*t,const float*s,const float*b,float*y,int k,int n,int mode){if(!mode){fp(x,w,b,y,k,n);return;}float sc;uint8_t q[k];int32_t out[n];int active[k/32];quant(x,q,active,k,&sc,0);ti2(q,t,out,k,n,mode-1);for(int j=0;j<n;j++)y[j]=out[j]*sc*s[j]+b[j];}
void mlp2(const float*x,int n,const float*w1,const uint8_t*t1,const float*s1,const float*b1,const float*w2,const uint8_t*t2,const float*s2,const float*b2,const float*w3,const uint8_t*t3,const float*s3,const float*b3,int m1,int m2,int m3,float*out){float h1[256],h2[128];for(int i=0;i<n;i++){layer2(x+i*64,w1,t1,s1,b1,h1,64,256,m1);relu(h1,256);layer2(h1,w2,t2,s2,b2,h2,256,128,m2);relu(h2,128);layer2(h2,w3,t3,s3,b3,out+i*10,128,10,m3);}}
'''
MODES=['fp32','int8_dense','int8_skip','packed2_dense','packed2_skip']
def pack2(w):
    z=(w.astype(np.int16)+1).astype(np.uint8)
    p=np.ascontiguousarray(z[:,0::4]|(z[:,1::4]<<2)|(z[:,2::4]<<4)|(z[:,3::4]<<6))
    assert np.array_equal(np.stack([(p>>i)&3 for i in (0,2,4,6)],axis=-1).reshape(w.shape).astype(np.int8)-1,w)
    return p

def measure(fn,sync=lambda:None,seconds=.009,rounds=3):
    for _ in range(3):fn()
    sync();t=time.perf_counter();fn();sync();dt=max(time.perf_counter()-t,1e-7)
    reps=max(1,min(3000,int(seconds/dt)));ts=[]
    for _ in range(rounds):
        sync();t=time.perf_counter()
        for __ in range(reps):fn()
        sync();ts.append((time.perf_counter()-t)*1e6/reps)
    return statistics.median(ts)

def native(td):
    flags=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    if 'avx2' not in flags or 'fma' not in flags:return None
    src=Path(td)/'autotune.c';so=Path(td)/'autotune.so';src.write_text(SOURCE)
    subprocess.run(['gcc','-O3','-mavx2','-mfma','-std=c11','-shared','-fPIC',str(src),'-o',str(so),'-lm'],check=True)
    lib=C.CDLL(str(so));lib.kernel2.argtypes=[C.c_void_p]*3+[C.c_int]*4;lib.kernel2.restype=None
    lib.mlp2.argtypes=[C.c_void_p,C.c_int]+[C.c_void_p]*12+[C.c_int]*3+[C.c_void_p];lib.mlp2.restype=None
    return lib

def micro(lib,args):
    rng=np.random.default_rng(42);rows=[];devices=['cpu']+(['cuda'] if torch.cuda.is_available() and not args.cpu_only else [])
    shapes=[(128,128),(512,512),(2048,2048)] if args.quick else [(64,256),(128,128),(256,128),(512,512),(1024,1024),(2048,2048),(4096,4096)]
    for k,n in shapes:
        w=rng.choice(np.array([-1,0,1],np.int8),size=(n,k));p=pack2(w)
        for batch in ([1,16] if args.quick else [1,4,16,64]):
            for sparse in (0,.5,.75):
                x=rng.integers(0,128,(batch,k),dtype=np.uint8)
                for row in x:row.reshape(-1,32)[rng.choice(k//32,size=int(k//32*sparse),replace=False)]=0
                ref=x.astype(np.int32)@w.astype(np.int32).T;cs=[];errors=[]
                def record(name,fn,output,bytes_,sync=lambda:None):
                    fn();sync();a=output();ok=np.array_equal(a,ref);cs.append(dict(name=name,us=measure(fn,sync,rounds=args.rounds),exact=bool(ok),max_abs_error=float(np.max(np.abs(a.astype(np.float64)-ref))),weight_bytes=int(bytes_)))
                for dev in devices:
                    sync=torch.cuda.synchronize if dev=='cuda' else lambda:None
                    X=torch.from_numpy(x.astype(np.int8)).to(dev);W=torch.from_numpy(w.T.copy()).to(dev)
                    for dtype in ([torch.float32,torch.float16] if dev=='cuda' else [torch.float32]):
                        xf=X.to(dtype);wf=W.to(dtype);out=torch.empty((batch,n),device=dev,dtype=dtype);name=f'{dev}:matmul:{str(dtype).split(".")[-1]}'
                        try:record(name,lambda:torch.mm(xf,wf,out=out),lambda:out.cpu().numpy(),w.size*out.element_size(),sync)
                        except Exception as e:errors.append(dict(name=name,error=str(e)[:250]))
                    name=f'{dev}:int8_ternary'
                    try:
                        out=torch.empty((batch,n),device=dev,dtype=torch.int32)
                        record(name,lambda:torch._int_mm(X,W,out=out),lambda:out.cpu().numpy(),w.nbytes,sync)
                    except Exception as e:errors.append(dict(name=name,error=str(e)[:250]))
                if lib is not None:
                    out=np.empty_like(ref);xx=ptr(x);yy=ptr(out)
                    for mode,name in enumerate(MODES[1:]):
                        ww=p if mode&2 else w;wp=ptr(ww)
                        record('cpu:avx2:'+name,lambda:lib.kernel2(xx,wp,yy,batch,k,n,mode),lambda:out.copy(),ww.nbytes)
                exact=[c for c in cs if c['exact']];best=min(exact,key=lambda c:c['us']);base=next(c for c in exact if c['name']=='cpu:matmul:float32');cpu=min((c for c in exact if c['name'].startswith('cpu:')),key=lambda c:c['us']);gpu=min((c for c in exact if c['name'].startswith('cuda:')),key=lambda c:c['us'],default=None)
                rows.append(dict(batch=batch,k=k,n=n,zero_block_fraction=sparse,winner=best['name'],speedup_vs_cpu_fp32=base['us']/best['us'],cpu_winner=cpu['name'],gpu_winner=gpu['name'] if gpu else None,candidates=cs,unsupported=errors))
                print(f'{batch:2}x{k}x{n} zero={sparse:.2f} {best["name"]:24} {base["us"]/best["us"]:6.2f}x',flush=True)
    return rows

def hybrid(lib,args):
    if not lib:return {'status':'skipped: AVX2/FMA unavailable'}
    d=load_digits();x=f32(d.data/16);y=d.target
    tr,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=42);va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=43)
    m=train(torch.from_numpy(x[tr]),torch.from_numpy(y[tr]),False);params=[]
    for l in m.layers:
        w=f32(l.weight.detach().numpy());q,s=ternary(l.weight);q=np.ascontiguousarray(q.numpy(),dtype=np.int8);params.append((w,q,pack2(q),f32(s.numpy().ravel()),f32(l.bias.detach().numpy())))
    def run(ids,modes,timing=True):
        xx=f32(x[ids]);out=np.empty((len(ids),10),np.float32);pa=[]
        for (w,q,p,s,b),mode in zip(params,modes):pa.extend([ptr(w),ptr(p if mode>=3 else q),ptr(s),ptr(b)])
        xp,op=ptr(xx),ptr(out);fn=lambda:lib.mlp2(xp,len(ids),*pa,*modes,op);fn();a=float((out.argmax(1)==y[ids]).mean());t=measure(fn,seconds=.006,rounds=args.rounds)/len(ids) if timing else None
        return dict(modes=list(modes),accuracy=a,us_per_sample=t),out.copy()
    baseline,ref=run(va,(0,0,0));m.eval()
    with torch.no_grad():assert np.max(np.abs(m(torch.from_numpy(x[va])).numpy()-ref))<.003
    candidates=[run(va,modes)[0] for modes in itertools.product(range(5),repeat=3)]
    valid=[c for c in candidates if c['accuracy']>=baseline['accuracy']-args.accuracy_budget-1e-12];best=min(valid,key=lambda c:c['us_per_sample']);chosen=tuple(best['modes']);test_base,_=run(te,(0,0,0));test_best,_=run(te,chosen);alltri,_=run(te,(1,1,1))
    _,t1=run(va,(1,1,1),False)
    for mode in (2,3,4):
        _,t2=run(va,(mode,mode,mode),False);assert np.array_equal(t1,t2),f'mode {mode} mismatch'
    print('MLP chosen',chosen,'validation',best,'test',test_best,flush=True)
    return dict(status='ok',mode_names=MODES,split=[len(tr),len(va),len(te)],accuracy_budget=args.accuracy_budget,candidates=len(candidates),eligible=len(valid),validation_baseline=baseline,validation_winner=best,test_baseline=test_base,test_winner=test_best,test_all_ternary=alltri,test_speedup=test_base['us_per_sample']/test_best['us_per_sample'],all_validation_candidates=candidates)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--quick',action='store_true');p.add_argument('--cpu-only',action='store_true');p.add_argument('--no-mlp',action='store_true');p.add_argument('--rounds',type=int,default=3);p.add_argument('--accuracy-budget',type=float,default=.01);p.add_argument('--output',default='hybrid_ternary_results.json');args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with tempfile.TemporaryDirectory() as td:
        lib=native(td);r=dict(cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor(),torch=torch.__version__,threads=args.threads,cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,scope='resident operands; exact integer-code outputs; no CPU/GPU transfers or activation quantization in microbench',microbench=micro(lib,args));r['mlp']=hybrid(lib,args) if not args.no_mlp else {'status':'disabled'};Path(args.output).write_text(json.dumps(r,indent=2));print('Saved',args.output,flush=True)
if __name__=='__main__':main()
