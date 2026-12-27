"""Exercise job construction, scheduling, duplicate avoidance and summary with fake worker I/O."""
import json,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import launch as l
def test():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        events=[]
        def fake(cmd,**kwargs):
            script=Path(cmd[8]).name
            args=[str(i) for i in cmd[9:]]
            def flag(f):
                return args[args.index("--"+f)+1]
            def args_end():
                return [int(i) for i in args[-3:]]
            if script=="hmask.py":
                mode,size,stream,location=args[:4]
                p=Path(location)
                k=int(stream)
                record=dict(mode=mode,stream=k,n=25 if mode=="smoke" else int(flag("n")))
                if mode=="bench":
                    record.pop("n")
                if mode=="probe":
                    record["ranking"]=[dict(plan=l.FIX,cost=2.)]
                    if size=="base":
                        record["ranking"].insert(0,dict(plan=[8,9,12],cost=1.))
                if mode=="planned":
                    record["refresh"]=args_end()
            else:
                assert script=="maskbit.py"
                mode=flag("policy")
                w,pow_=map(float,[flag("w"),flag("power")])
                k,n=map(int,[flag("split_id"),flag("n")])
                p=Path(flag("out"))/f"{mode}_w{w:g}_p{pow_:g}_s{k}_n{n}.json"
                record=dict(policy=mode,split_id=k,n=n,w=w,power=pow_)
            if k in [6304,6305,6306]:
                assert (p.parent/"freeze.json").is_file()
            assert not p.exists()
            events.append(p)
            T={"late":11,"std":8}.get(mode,13)
            record.update(total_nfe=16,cond_nfe=T,uncond_nfe=16-T,fid=5.,IS=0.,precision=0.,recall=0.,coverage=0.)
            p.write_text(json.dumps(record))
        def run(stage):
            with patch.object(sys,"argv",["launch.py",stage,"--out",str(root)]):
                l.main()
        with patch.object(l,"RL",Path(__file__)),patch.object(l.subprocess,"run",fake),patch("builtins.print"):
            for stage in ("base","small","mb","bench","report","base"):
                run(stage)
        assert len(events)==(3+12)+(3+9)+(24+12)+1
        print("PASS 64 simulated jobs including fresh runs, MaskBit grid, report and no-op resume")
if __name__=="__main__":
    test()
