"""Run from a clean, dedicated R6 folder. plan is read only. No SSH or background tasks."""
import argparse,datetime,hashlib,itertools,json,math,os,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

ROOT=Path(__file__).resolve().parent
RL=Path(os.environ.get("R6_LOCK","/fast/wencl/results_icml27_01_09_20261223_1300/scripts/run_locked.sh"))
FIX=(8,10,12)
GRID=list(itertools.product([0.6,3.2,7.1],[1.,3.]))
H=["late","old","fixed"]
MB=["std","late","old","fixed"]

def sha(path):
    with open(path,"rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
        return h.hexdigest()

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def lock(p,d):
    if p.exists():
        if read(p)["record"]!=d:
            raise RuntimeError(f"{p} differs, use separate output for revised protocol")
        return
    blob=json.dumps(dict(utc=stamp(),record=d),indent=2,allow_nan=False)
    with p.open("x",encoding="utf8") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["plan","base","small","mb","bench","report"])
    ap.add_argument("--offset",type=int,default=6300)
    ap.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    ap.add_argument("--out",type=Path,default=Path("out"))
    a=ap.parse_args()
    if a.offset<100 or len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0:
        raise ValueError("check stream range and GPU list")
    out=a.out.resolve()
    s=a.offset
    ev=[s+4,s+5,s+6]
    config=dict(streams=dict(smoke=s,dev=s+1,diagnosis=s+2,bench=s+3,evaluation=ev),
                fixed=list(FIX),weights=dict(base=3.2,small=3.2*1.1258),prefix=.95,
                mb_grid=GRID,mb_dev_n=3000,probe_n=1000,eval_n=10000,
                sha256={p.name:sha(p) for p in sorted(ROOT.glob("*.py"))})
    config=json.loads(json.dumps(config))
    if a.stage=="plan":
        print(json.dumps(config,indent=2))
        return
    if a.stage=="report":
        if read(out/"design.json")["record"]["streams"]!=config["streams"]:
            raise ValueError("specify the same --offset used for the run")
        print(report(out,ev))
        return
    if not RL.is_file():
        raise FileNotFoundError(RL)
    out.mkdir(parents=True,exist_ok=True)
    lock(out/"design.json",config)
    slots=Queue()
    for i in a.gpus:
        slots.put(i)
    def execute(job):
        path,args=job
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            read(path)
            return
        gpu=slots.get()
        try:
            log=path.with_suffix(".log")
            name="r6_"+path.parent.name+"_"+path.stem
            print(stamp(),gpu,name,flush=True)
            env=dict(os.environ)
            env["PYTHONPATH"]="/home/vsd/pylib"+os.pathsep+env.get("PYTHONPATH","")
            subprocess.run(["bash",str(RL),"65",str(gpu),name,"14GB",str(log),sys.executable,
                str(ROOT/args[0]),*map(str,args[1:])],cwd=ROOT,env=env,check=True)
            read(path)
        finally:
            slots.put(gpu)
    def run(jobs):
        with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
            list(pool.map(execute,jobs))
    size=a.stage if a.stage!="bench" else "base"
    dst=out/size
    def hjob(mode,k,pl=FIX):
        p=dst/f"{mode}_{k}.json"
        return p,["hmask.py",mode,size,k,p,"--n",1000 if mode=="probe" else 10000,"--plan",*pl]
    def mbjob(mode,hyp,k,n):
        w,pow_=hyp
        p=dst/f"{mode}_w{w:g}_p{pow_:g}_s{k}_n{n}.json"
        return p,["maskbit.py","--out",dst,"--policy",mode,"--split_id",k,"--n",n,
                  "--w",w,"--power",pow_]
    if size=="mb":
        # Each policy receives the same six trials. Evaluation starts only after freeze.
        jobs=[mbjob(mode,h,s+1,3000) for h in GRID for mode in MB]
        run(jobs)
        selected={}
        for mode in MB:
            def score(h):
                rec=read(mbjob(mode,h,s+1,3000)[0])
                if not math.isfinite(rec["fid"]) or rec["total_nfe"]!=16:
                    raise ValueError(mode)
                return rec["fid"]
            selected[mode]=list(min(GRID,key=score))
        lock(dst/"freeze.json",dict(selected=selected,dev={p.name:sha(p) for p,_ in jobs}))
        run([mbjob(mode,selected[mode],k,10000) for k in ev for mode in MB])
    elif a.stage=="bench":
        plan=read(dst/"freeze.json")["record"]["selected"]
        run([hjob("bench",s+3,plan)])
    else:
        run([hjob("smoke",s)])
        dev=hjob("probe",s+1)
        run([dev])
        r=read(dev[0])
        pl=r["ranking"][0]["plan"]
        lock(dst/"freeze.json",dict(selected=pl,dev_sha=sha(dev[0]),size=size,
                                   mode="residual",criterion="sum_forward_KL_over_tokens"))
        # If the selected policy is fixed, count it once only.
        modes=H+([] if tuple(pl)==FIX else ["planned"])
        run([hjob("probe",s+2)]+[hjob(mode,k,pl) for k in ev for mode in modes])
    print(report(out,ev,[size]))

def report(out,ev,names=("base","small","mb")):
    lines=["Positive paired differences indicate lower FID for the second policy."]
    for name in names:
        d=out/name
        if not (d/"freeze.json").is_file():
            continue
        sel=read(d/"freeze.json")["record"]["selected"]
        rows={}
        lines.append(f"\n{name}  frozen {sel}")
        if name!="mb":
            for p in sorted(d.glob("probe_*.json")):
                obj=read(p)
                scores={tuple(r["plan"]):r["cost"] for r in obj["ranking"]}
                lines.append(f'{p.name} token KL per image, fixed {scores[FIX]:.4f}, selected {scores[tuple(sel)]:.4f}')
        for p in sorted(d.glob("*.json")):
            r=read(p)
            if r.get("mode") in ("bench","probe","smoke") or r.get("n")!=10000:
                continue
            k=r.get("stream",r.get("split_id"))
            mode=r.get("mode",r.get("policy"))
            if k not in ev or r["cond_nfe"]+r["uncond_nfe"]!=16:
                raise ValueError(p)
            if name=="mb" and [r["w"],r["power"]]!=sel[mode]:
                raise ValueError("MB selection mismatch")
            if mode=="planned" and r["refresh"]!=sel:
                raise ValueError("plan changed")
            if k in rows.setdefault(mode,{}):
                raise ValueError("duplicate "+str(p))
            rows[mode][k]=r
        wanted=MB if name=="mb" else H+([] if tuple(sel)==FIX else ["planned"])
        if not all(set(rows.get(m,{}))==set(ev) for m in wanted):
            lines.append("Incomplete: no comparison.")
            continue
        for m in wanted:
            vals=[rows[m][k]["fid"] for k in ev]
            means={key:round(sum(rows[m][k][key] for k in ev)/3,5)
                   for key in ["fid","IS","precision","recall","coverage"]}
            lines.append(f"{m} {vals} {means}")
        for left,right in itertools.combinations(wanted,2):
            ds=[rows[left][k]["fid"]-rows[right][k]["fid"] for k in ev]
            lines.append(f"{left} minus {right}: {ds}, mean {sum(ds)/3:.6f}")
        if name!="mb" and tuple(sel)==FIX:
            lines.append("No schedule change. No incremental FID claim.")
    return "\n".join(lines)

if __name__=="__main__":
    main()
