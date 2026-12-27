"""Isolate the MaskBit guidance block, including the actual code in the R5 and R6 loops."""
import ast, math
from pathlib import Path
import torch

def extract(name):
    tree=ast.parse(Path(__file__).with_name(name).read_text("utf8"))
    loop=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=="i < st")
    return compile(ast.Module(body=[loop],type_ignores=[]),name,"exec")

def test_mb():
    from types import SimpleNamespace
    r5=extract("r5_mb_ref.py")
    r6=extract("maskbit.py")
    torch.manual_seed(9)
    for mode,T,st,stride in [("std",8,0,1),("late",11,6,1),("old",13,7,2),("fixed",13,7,2)]:
        for w,power in [(.6,1.),(3.2,1.),(7.1,3.)]:
            calls=[]
            def fwd(z,y,drop):
                assert drop
                calls.append(i)
                return u[i]
            env=dict(T=T,st=st,stride=stride,math=math,top_p=.95,w_base=w,spow=power,
                     fwd=fwd,masked_tokens=None,labels=None,a=SimpleNamespace(policy=mode))
            c,u=torch.randn(2,T,2,7,2,16)
            r5env=dict(env)
            for i in range(T):
                env.update(i=i,c_logits=c[i])
                exec(r6,env)
                if i<st:
                    expected=c[i]
                else:
                    r=i-(i-st)%stride
                    scale=.5*w*(1-math.cos(math.pi*(i/T)**power))
                    expected=c[i]+scale*((c[r] if mode=="fixed" else c[i])-u[r])
                torch.testing.assert_close(env["logits"],expected)
            assert T+len(calls)==16
            if mode!="fixed":
                for i in range(T):
                    env.update(i=i,c_logits=c[i])
                    r5env.update(i=i,c_logits=c[i])
                    exec(r5,r5env)
                    exec(r6,env)
                    assert torch.equal(env["logits"],r5env["logits"])
    print("PASS MaskBit 4 modes, current weight times unscaled residual, R5 guidance parity, 16 calls")

if __name__=="__main__":
    test_mb()
