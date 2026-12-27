"""Single worker under the same GPU lock as R5. Use launch.py for controlled runs."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from refresh import FIXED, sample, summarize
import r5_ref as m

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["probe","late","fixed","old","planned","bench","smoke"])
    ap.add_argument("size",choices=["base","small"])
    ap.add_argument("stream",type=int)
    ap.add_argument("out",type=Path)
    ap.add_argument("--plan",type=int,nargs=3,default=FIXED)
    ap.add_argument("--n",type=int,default=10000)
    a=ap.parse_args()
    a.out.parent.mkdir(exist_ok=True,parents=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    root=Path(m.VSD)/"Halton-MaskGIT"/"saved_networks"
    dev=torch.device("cuda")
    vit,vq=m.load_models(str(root/f"ImageNet_256_{a.size}.pth"),str(root/"vq_ds16_c2i.pt"),a.size,dev)
    vit.eval()
    vq.eval()
    w=3.2*(1.1258 if a.size=="small" else 1.)
    base=torch.tensor(json.loads(Path(m.ORDERS_PATH).read_text())["vac"],dtype=torch.long)
    if not torch.equal(base.sort().values,torch.arange(m.N)):
        raise ValueError("vac order is not a permutation")
    ks={T:list(map(int,m.schedule(T,"arccos"))) for T in (11,13)}
    def inputs(lo,B):
        orders,us=[],[]
        for i in range(lo,lo+B):
            rng=np.random.default_rng(np.random.SeedSequence([20261223,51,a.stream,i]))
            dy,dx=map(int,rng.integers(0,m.H,2))
            orders.append(((base//m.H+dy)%m.H)*m.H+(base%m.H+dx)%m.H)
            us.append(rng.random(m.N))
        return (torch.arange(lo,lo+B,device=dev)%1000,torch.stack(orders).to(dev),
                torch.tensor(np.stack(us),device=dev).clamp_(1e-12,1-1e-12))

    def one(mode,data):
        calls=[0,0]
        def fwd(z,y,drop):
            calls[int(drop)]+=1
            return vit(z.view(-1,m.H,m.H),y,torch.full((len(y),),drop,dtype=torch.bool,device=dev)).float()[...,:m.V]
        T=11 if mode=="late" else 13
        pl=tuple(range(7,12)) if T==11 else (tuple(a.plan) if mode=="planned" else FIXED)
        code,z=sample(fwd,m.draw_from_logits,*data,ks[T],m.MASK,w,pl,
                      mode if mode in ("old","late") else "residual",mode=="probe")
        if calls!=[T,(19 if mode=="probe" else 16)-T]:
            raise RuntimeError(calls)
        return code,z
    def decode(code):
        return torch.cat([vq.decode_code(c.view(-1,m.H,m.H)).clamp(-1,1)
                          for c in code.split(25)])
    out=dict(mode=a.mode,size=a.size,stream=a.stream,w=w,ks=ks,device=torch.cuda.get_device_name(0),
             torch=str(torch.__version__),order_hash=hashlib.sha256(base.numpy().tobytes()).hexdigest())
    if a.mode=="bench":
        rows=[]
        modes=["late","fixed","old"]+(["planned"] if tuple(a.plan)!=FIXED else [])
        for bs in (1,125):
            batches=32 if bs==1 else 8
            data=[inputs(i*bs,bs) for i in range(batches)]
            for incl in (False,True):
                for mode in modes:
                    def timed(d):
                        c,_=one(mode,d)
                        if incl:
                            decode(c)
                    for _ in range(3):
                        timed(data[0])
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    times=[]
                    for _ in range(3):
                        start=time.perf_counter()
                        for d in data:
                            timed(d)
                        torch.cuda.synchronize()
                        times.append(1000*(time.perf_counter()-start)/(bs*batches))
                    rows.append(dict(mode=mode,bs=bs,batches=batches,decode=incl,
                                     ms_per_image=times,median_ms=float(np.median(times)),
                                     peak_GiB=torch.cuda.max_memory_allocated()/2**30))
        out.update(bench=rows,selected=list(a.plan))
    elif a.mode=="smoke":
        # Reference parity uses the unmodified R5 run_arm, extracted for this test.
        from check import get_reference
        data=inputs(0,25)
        def fwd(z,y,drop):
            return vit(z.view(-1,m.H,m.H),y,torch.full((len(y),),drop,dtype=torch.bool,device=dev)).float()[...,:m.V]
        ref=get_reference(fwd,m.schedule,m.N,m.MASK,m.V)
        for mode in ("late","fixed","old"):
            T=11 if mode=="late" else 13
            expected=ref(*data,T,6 if T==11 else 7,1 if T==11 else 2,
                         "residual" if mode=="fixed" else mode=="old",w,.95)
            actual,_=one(mode,data)
            if not torch.equal(actual,expected):
                raise RuntimeError("R5 parity failed: "+mode)
        _,z=one("probe",data)
        summarize(z.cpu().numpy(),ks[13])
        out.update(reference_token_parity=True,n=25)
    else:
        probe=a.mode=="probe"
        bs=25 if probe else 125
        if a.n%1000 or a.n<1000:
            raise ValueError("Require class balance")
        traces,feats,logits=[],[],[]
        if not probe:
            inc=m.FeatureExtractorInceptionV3("inception-v3-compat",["2048","logits_unbiased"],
                feature_extractor_weights_path=str(root/"weights-inception-2015-12-05-6726825d.pth")).to(dev).eval()
        for i in range(0,a.n,bs):
            code,z=one(a.mode,inputs(i,bs))
            if torch.any(code==m.MASK):
                raise RuntimeError("incomplete image")
            if probe:
                traces.append(z.cpu().numpy())
            else:
                if i==0:
                    from PIL import Image
                    arr=decode(code[:8]).add(1).mul(127.5).round().byte().permute(0,2,3,1).cpu().numpy()
                    Image.fromarray(np.concatenate(arr,axis=1)).save(a.out.with_suffix(".png"))
                for chunk in code.split(25):
                    f,l=inc(m.clean_resize_batch(decode(chunk)).to(dev))
                    feats.append(f.float().cpu())
                    logits.append(l.float().cpu())
            if (i//bs)%10==0:
                print(a.size,a.mode,a.stream,i+bs,flush=True)
        if probe:
            z=np.concatenate(traces)
            np.save(a.out.with_suffix(".npy"),z)
            out.update(summarize(z,ks[13]))
            out.update(n=a.n,cond_nfe=13,uncond_nfe=6)
        else:
            f=torch.cat(feats)
            metrics=m.fid_from_feats(f.double(),torch.cat(logits),str(root/"ImageNet_256_train_stats.pt"))
            metrics.update(m.compute_prdc(torch.load(m.VSD+"/results/real_feats.pt",weights_only=False)["feats"][:10000],f,3,dev))
            np.savez_compressed(a.out.with_suffix(".npz"),feat=f.numpy(),index=np.arange(a.n),label=np.arange(a.n)%1000)
            T=11 if a.mode=="late" else 13
            out.update(n=a.n,cond_nfe=T,uncond_nfe=16-T,refresh=list(range(7,12)) if T==11 else
                       (list(a.plan) if a.mode=="planned" else list(FIXED)),**metrics)
    blob=json.dumps(out,indent=2,allow_nan=False)
    with a.out.open("x") as fp:
        fp.write(blob)
    print(blob,flush=True)

if __name__=="__main__":
    main()
