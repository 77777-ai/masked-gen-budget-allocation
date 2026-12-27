"""R6, one-based rounds. No model imports. Pairs indexed by (last refresh, current round)."""
import itertools
import math
import numpy as np
import torch

FIXED=(8,10,12)
PLANS=[(8,)+x for x in itertools.combinations(range(9,14),2)]
EDGES=list(itertools.combinations(range(8,14),2))

def edges(plan):
    if tuple(plan) not in PLANS:
        raise ValueError(plan)
    return [(max(r for r in plan if r<t),t) for t in range(9,14) if t not in plan]

def rank(cost):
    if set(cost)!=set(EDGES) or not all(math.isfinite(v) and v>=-1.e-8 for v in cost.values()):
        raise ValueError("bad edge costs")
    scores=[dict(plan=p,cost=math.fsum(cost[e] for e in edges(p))) for p in PLANS]
    return sorted(scores,key=lambda x:(x["cost"],x["plan"]!=FIXED,x["plan"]))

def summarize(obs,ks):
    # Each row is one image. KL already sums over the positions committed this round.
    z=np.asarray(obs,dtype=np.float64)
    if z.ndim!=3 or z.shape[1:]!=(len(EDGES),2) or not np.isfinite(z).all():
        raise ValueError("incorrect trace")
    mean=z.mean(0)
    weighted={e:float(row[0]) for e,row in zip(EDGES,mean)}
    avg={e:v/ks[e[1]-1] for e,v in weighted.items()}
    mse={e:float(row[1]) for e,row in zip(EDGES,mean)}
    return dict(ranking=rank(weighted),round_mean_diagnostic=rank(avg),
                centered_mse_diagnostic=rank(mse),
                edges=[dict(r=r,t=t,positions=ks[t-1],kl_sum=weighted[r,t],
                            kl_mean=avg[r,t],centered_mse_sum=mse[r,t]) for r,t in EDGES])

def take(arr,idx):
    return arr.gather(1,idx.unsqueeze(-1).expand(-1,-1,arr.size(-1)))

def sample(fwd,draw,y,order,U,ks,mask,w,refresh=FIXED,mode="residual",probe=False):
    """probe=True runs the 19-NFE reference and measures all counterfactuals on it."""
    T=len(ks)
    refresh=tuple(refresh)
    if T==11:
        if refresh!=tuple(range(7,12)) or probe or mode!="late":
            raise ValueError("bad 11-round control")
    elif T==13:
        if mode not in ("residual","old") or refresh not in PLANS:
            raise ValueError("bad cache rule")
    else:
        raise ValueError("T must be 11 or 13")
    if sum(ks)!=order.shape[1] or min(ks)<=0:
        raise ValueError("incomplete schedule")
    code=torch.full_like(order,mask)
    ptr=0
    ucount=0
    previous={}
    diagnostics={}
    for t,k in enumerate(ks,1):
        pos=order[:,ptr:ptr+k]
        c=fwd(code,y,False)
        x=take(c,pos)
        if t<refresh[0]:
            g=x
        elif probe or t in refresh:
            u=fwd(code,y,True)
            ucount+=1
            g=x+w*(x-take(u,pos))
            if probe:
                logp=g.double().log_softmax(-1)
                p=logp.exp()
                for r,delta in previous.items():
                    alt=x+w*take(delta,pos)
                    kl=(p*(logp-alt.double().log_softmax(-1))).sum((-1,-2))
                    d=alt.double()-g.double()
                    mse=(d-d.mean(-1,keepdim=True)).square().mean(-1).sum(-1)
                    diagnostics[r,t]=torch.stack((kl,mse),1)
                if t<T:
                    previous[t]=c-u
            elif mode!="late":
                saved=c-u if mode=="residual" else u
            del u
        else:
            z=take(saved,pos)
            g=x+w*(z if mode=="residual" else x-z)
        tok=draw(g,U.gather(1,pos),top_p=0.95 if t<refresh[0] else 1.0)
        code.scatter_(1,pos,tok)
        ptr+=k
        del c,x,g
    if T+ucount!=(19 if probe else 16):
        raise RuntimeError("budget violation")
    trace=torch.stack([diagnostics[e] for e in EDGES],dim=1) if probe else None
    return code,trace
