from lib import *
import pickle,os
d=pickle.load(open("pre.pkl","rb"));B0=jax.tree.map(jnp.array,d["P"])
OUT={"vocab":V,"cfg":dict(ctx=CTX,d=D,h=H,l=L),"params":int(sum(x.size for x in B0.values())),"curve":d["curve"],"snaps":d["snaps"],"tokens_seen":d["seen"],"eval":{}}
CK={"base":B0};OUT["eval"]["base"]=score(B0);print(OUT["eval"],flush=True)
P=B0;n=160;opt,step=trainer(ce,3e-4,n);S=opt.init(P);c=[]
for i in range(n+1):
    if i%10==0: z=score(P,200);c.append([i,z["right"],z["unk_made"]])
    if i<n: P,S,v=step(P,S,sft(64))
OUT["sft_curve"]=c;CK["sft"]=P;OUT["eval"]["sft"]=score(P);print(c,OUT["eval"]["sft"],flush=True)
R=P
def dpo(P,b):
    tw,mw,tl,ml,rw,rl=b;s=lambda t,m:(lp(P,t)*m[:,1:]).sum(-1)
    w=s(tw,mw)
    return -jax.nn.log_sigmoid(.1*((w-rw)-(s(tl,ml)-rl))).mean()-.2*(w/mw[:,1:].sum(-1)).mean()  # DPO plus a little ordinary training on the better reply
ref=jax.jit(lambda t,m:(lp(R,t)*m[:,1:]).sum(-1))
def pairs(B):
    w=[];l=[]
    for _ in range(B):
        F=facts()
        if rng.random()<.5: a,o=unknown(F);p=st(F)+" "+q(a,o);good,bad="i do not know .",f"{pick([f[2] for f in F])} ."
        else: a,o,cc=F[rng.integers(len(F))];p=st(F)+" "+q(a,o);good,bad=f"{cc} .","i do not know ."
        w.append(pa(p,good));l.append(pa(p,bad))
    f=lambda z:(np.stack([a for a,_ in z]),np.stack([b for _,b in z]));tw,mw=f(w);tl,ml=f(l);return tw,mw,tl,ml,ref(tw,mw),ref(tl,ml)
n=500;opt,step=trainer(dpo,float(os.environ.get("DLR",2e-4)),n);S=opt.init(P);c=[]
for i in range(n+1):
    if i%25==0: z=score(P,200);c.append([i,z["right"],z["unk_idk"]]);print(c[-1],end=" ",flush=True)
    if i<n: P,S,v=step(P,S,pairs(64))
OUT["dpo_curve"]=c;CK["dpo"]=P;OUT["eval"]["dpo"]=score(P);print("\n",OUT["eval"]["dpo"])
T0="Ana 's kite is red . Ben 's ball is blue ."
for k in CK: print(k,gen(CK[k],[T0+" "+q("Ana","kite"),T0+" "+q("Ben","ball"),T0+" "+q("Tom","hat"),T0+" "+q("Ana","ball")],8))
OUT["shapes"]=[[k,list(v.shape)] for k,v in P.items()];OUT["init"]=0
OUT["w"]={k:base64.b64encode(np.concatenate([np.asarray(p[n]).ravel() for n,_ in OUT["shapes"]]).astype(np.float16).tobytes()).decode() for k,p in CK.items()}
t=enc(T0+" "+q("Ana","kite"));OUT["check"]=dict(t=t,logits={k:[round(float(x),3) for x in fwd(p,jnp.array([t]))[0,-1]] for k,p in CK.items()})
json.dump(OUT,open("out.json","w"))
