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

def main():
    torch.set_num_threads(1)
    d=load_digits();x=f32(d.data/16);y=d.target
    xa,xb,ya,yb=train_test_split(x,y,test_size=.25,stratify=y,random_state=42)
    xt,yt=torch.from_numpy(xa),torch.from_numpy(ya)
    print('Training FP32 and ternary QAT...',flush=True)
    m=train(xt,yt,False);t=train(xt,yt,True)
    fp_args=[];tr_args=[];zs=[]
    for l in m.layers:fp_args.extend([f32(l.weight.detach().numpy()),f32(l.bias.detach().numpy())])
    for l in t.layers:
        q,s=ternary(l.weight);w=np.ascontiguousarray(q.numpy(),dtype=np.int8);zs.append(float((w==0).mean()));tr_args.extend([w,f32(s.numpy().ravel()),f32(l.bias.detach().numpy())])
    with tempfile.TemporaryDirectory() as td:
        src=Path(td)/'bench.c';so=Path(td)/'bench.so';src.write_text(SOURCE)
        subprocess.run(['gcc','-O3','-mavx2','-mfma','-std=c11','-shared','-fPIC',str(src),'-o',str(so),'-lm'],check=True)
        lib=C.CDLL(str(so));lib.run_tri.restype=C.c_longlong
        out=np.zeros((len(xb),10),np.float32);out2=out.copy();out3=out.copy()
        def fp_run(r):lib.run_fp(ptr(xb),len(xb),r,*map(ptr,fp_args),ptr(out))
        def tr_run(r,skip,o):return lib.run_tri(ptr(xb),len(xb),r,*map(ptr,tr_args),ptr(o),skip)
        fp_run(1);tr_run(1,0,out2);omit=tr_run(1,1,out3)
        assert np.array_equal(out2,out3),'skip changes output'
        with torch.no_grad():
            reference=t(torch.from_numpy(xb)).numpy();fp_ref=m(torch.from_numpy(xb)).numpy()
        assert np.max(np.abs(reference-out2))<.03,(np.max(np.abs(reference-out2)))
        assert np.array_equal(reference.argmax(1),out2.argmax(1)), "C and Torch class predictions differ"
        assert np.max(np.abs(fp_ref-out))<.003
        acc=[float((o.argmax(1)==yb).mean()) for o in (out,out2,out3)]
        times=[bench(fp_run,100)[0],bench(lambda r:tr_run(r,0,out2),100)[0],bench(lambda r:tr_run(r,1,out3),100)[0]]
        print('Network done',flush=True)
        # Large-layer kernel isolation. Identical ternary weights and unsigned activation codes for all variants.
        rng=np.random.default_rng(42);ni=no=2048;w=rng.choice(np.array([-1,0,1],np.int8),size=(no,ni));wf=f32(w);s=np.ones(no,np.float32);b=np.zeros(no,np.float32);lx=rng.integers(0,256,ni,dtype=np.uint8);lf=f32(lx);o1=b.copy();o2=b.copy();o3=b.copy();large=[]
        for sparsity in (0,.5,.75):
            xq=lx.copy();xq[:int(ni/32*sparsity)*32]=0;xf=f32(xq)
            def lfp(r):lib.large_fp(ptr(xf),ptr(wf),ptr(b),ptr(o1),ni,no,r)
            def ltr(r,skip,o):lib.large_tri(ptr(xq),ptr(w),ptr(s),ptr(b),ptr(o),ni,no,r,skip)
            lfp(1);ltr(1,0,o2);ltr(1,1,o3);assert np.array_equal(o1,o2) and np.array_equal(o2,o3)
            ts=[bench(lfp,50)[0],bench(lambda r:ltr(r,0,o2),50)[0],bench(lambda r:ltr(r,1,o3),50)[0]]
            large.append({'zero_block_fraction':sparsity,'us':[v*1e6 for v in ts],'fp_to_ternary':ts[0]/ts[1],'dense_to_skip':ts[1]/ts[2],'fp_to_skip':ts[0]/ts[2]})
        totalblocks= len(xb)*(2*256+8*128+4*10)
        result={'cpu':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()),'train':len(xa),'test':len(xb),'architecture':[64,256,128,10],'accuracy':dict(zip(['fp32','ternary','ternary_skip'],acc)),'latency_us_per_sample':dict(zip(['fp32','ternary','ternary_skip'],[v/len(xb)*1e6 for v in times])),'fp_to_ternary':times[0]/times[1],'fp_to_skip':times[0]/times[2],'dense_to_skip':times[1]/times[2],'zero_weight_fraction':zs,'omitted_block_fraction':omit/totalblocks,'max_c_vs_torch_ternary_logit_error':float(np.max(np.abs(reference-out2))),'skip_bitwise_equal':True,'weights_bytes_fp32':sum(w.nbytes for w in fp_args[::2]),'weights_bytes_int8':sum(w.nbytes for w in tr_args[::3]),'large_layer':large}
        p=Path(__file__).with_name('ternary_step_results.json');p.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
