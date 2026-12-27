"""CPU fixtures only. No checkpoints or real images. Run python check.py."""
import ast, math, tempfile, json, itertools, os
from pathlib import Path
import numpy as np
import torch
from refresh import sample,FIXED,PLANS,EDGES,rank,summarize,take
from launch import report,lock

def get_reference(fwd,schedule,N,MASK,V):
    tree=ast.parse(Path(__file__).with_name("r5_ref.py").read_text("utf8"))
    tree.body=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in ("run_arm","draw_from_logits")]
    assert len(tree.body)==2
    env=dict(torch=torch,dev=next_device(fwd),fwd=fwd,schedule=schedule,N=N,MASK=MASK,V=V)
    exec(compile(tree,"r5_fixture","exec"),env)
    return env["run_arm"]

def next_device(fwd):
    # The deployed smoke test calls this on a CUDA host, CPU fixtures override the name.
    return getattr(fwd,"device",torch.device("cuda" if torch.cuda.is_available() else "cpu"))

def test():
    torch.set_num_threads(2)
    torch.manual_seed(3)
    n,v,b=39,19,5
    ks={13:[1,1,1,2,2,2,2,3,3,4,4,5,9],11:[1,2,2,2,3,3,3,4,5,6,8]}
    order=torch.rand(b,n).argsort(-1)
    u=torch.rand(b,n,dtype=torch.double)
    y=torch.arange(b)
    calls=[]
    def fwd(z,y,drop):
        calls.append(drop)
        h=z.float().sum(-1)[:,None,None]/70
        j=torch.arange(v)[None,None,:]
        return torch.sin(h*(1+.04*j)+j*.7+torch.arange(n)[None,:,None]/17+(.1*h+.3)*drop)
    fwd.device=torch.device("cpu")
    ref=get_reference(fwd,lambda t,s:ks[t],n,v,v)
    draw=ref.__globals__["draw_from_logits"]
    for w in (3.2,3.2*1.1258):
        for mode in ("old","residual","late"):
            T=11 if mode=="late" else 13
            pl=tuple(range(7,12)) if mode=="late" else FIXED
            expected=ref(y,order,u,T,pl[0]-1,1 if T==11 else 2,
                         "residual" if mode=="residual" else mode=="old",w,.95)
            calls.clear()
            actual,_=sample(fwd,draw,y,order,u,ks[T],v,w,pl,mode)
            assert torch.equal(actual,expected) and len(calls)==16 and sum(calls)==16-T
    print("PASS exact R5 per-token parity on synthetic inputs, 3 controls x 2 weights")
    calls.clear()
    w=3.2
    c,tr=sample(fwd,draw,y,order,u,ks[13],v,w,probe=True)
    assert len(calls)==19 and sum(calls)==6 and tr.shape==(b,15,2)
    fresh=ref(y,order,u,13,7,1,True,w,.95)
    assert torch.equal(c,fresh)
    data=summarize(tr.numpy(),ks[13])
    # Independent teacher-forced reconstruction. Check all 15 edge costs, including skipped edges.
    z=torch.full_like(c,v)
    cache={}
    offset=0
    for t,k in enumerate(ks[13],1):
        pos=order[:,offset:offset+k]
        if t>=8:
            x=fwd(z,y,False)
            cache[t]=x-fwd(z,y,True)
            def distribution(r):
                return torch.distributions.Categorical(logits=take(x+w*cache[r],pos).double())
            for r in range(8,t):
                d=torch.distributions.kl_divergence(distribution(t),distribution(r)).sum(1)
                torch.testing.assert_close(d,tr[:,EDGES.index((r,t)),0],atol=2e-10,rtol=2e-9)
        z.scatter_(1,pos,c.gather(1,pos))
        offset+=k
    for pl in PLANS:
        calls.clear()
        o,_=sample(fwd,draw,y,order,u,ks[13],v,w,pl)
        assert not (o==v).any() and len(calls)==16 and sum(calls)==3
        assert [i+1 for i,d in enumerate(calls) if d]==[r+j+1 for j,r in enumerate(pl)]
    assert len(data["ranking"])==10 and len(set(PLANS))==10
    assert rank(dict.fromkeys(EDGES,0.))[0]["plan"]==FIXED
    try:
        rank(dict.fromkeys(EDGES,float("nan")))
        raise AssertionError()
    except ValueError:
        pass
    print("PASS 19-call reference parity, 15 KL edges, 10 feasible schedules, tie and NaN")
    # Enumerate binary histories to check the direction and site weights of path KL.
    direct=chain=0.
    for seq in itertools.product([0,1],repeat=4):
        pp=qq=1.
        for t,x in enumerate(seq):
            head=sum(seq[:1] if t in (1,2) else seq[:t])
            p=.25+.09*head
            q=p if t==0 else .39+.03*head
            pp*=p if x else 1-p
            qq*=q if x else 1-q
        direct+=pp*math.log(pp/qq)
        for t in (1,2,3):
            head=sum(seq[:1] if t in (1,2) else seq[:t])
            p=.25+.09*head
            q=.39+.03*head
            chain+=pp*(p*math.log(p/q)+(1-p)*math.log((1-p)/(1-q)))
    assert direct>0 and abs(direct-chain)<1e-12
    print("PASS enumerated KL chain with a two-token parallel round")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        d=root/"base"
        d.mkdir()
        lock(d/"freeze.json",dict(selected=list(FIXED)))
        try:
            lock(d/"freeze.json",dict(selected=[8,9,10]))
            raise AssertionError()
        except RuntimeError:
            pass
        assert "Incomplete" in report(root,[1,2,3])
        for mode in ("fixed","old","late"):
            for k in (1,2,3):
                record=dict(mode=mode,n=10000,stream=k,cond_nfe=13,uncond_nfe=3,
                    fid=5.,IS=0,precision=0,recall=0,coverage=0)
                (d/f"{mode}_{k}.json").write_text(json.dumps(record))
        assert "No schedule change" in report(root,[1,2,3])
    print("PASS frozen selection rejects changes, partial data guard, no duplicated arm")

if __name__=="__main__":
    test()
