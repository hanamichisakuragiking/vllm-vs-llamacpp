from lib import *
import pickle
P=init(jax.random.PRNGKey(1));print("params",sum(x.size for x in P.values()))
N=9000;opt,step=trainer(ce,3e-3,N);S=opt.init(P);curve=[];snaps=[];seen=0;t0=time.time()
SN=[0,30,100];SP=["Ana 's kite is red . Ben 's ball is blue .","Mei 's"]
val=pre(256);vf=jax.jit(ce);PR=[(a.split(" what color is ")[0]+" "+a.split(" what color is ")[1][:-2]+" is",c) for a,c in A[:300]]
for i in range(N+1):
    if i%50==0: curve.append([i,round(float(vf(P,val)),4)])
    if i in SN or i%250==0:
        g=gen(P,[p for p,_ in PR],1);acc=sum(x==c for x,(_,c) in zip(g,PR))/300
        d=dict(step=i,loss=curve[-1][1] if i%50==0 else round(float(vf(P,val)),4),lookup=acc,out=gen(P,SP,14,.7,3));snaps.append(d);print(int(time.time()-t0),d,flush=True)
    if i%1000==0: pickle.dump(jax.tree.map(np.asarray,P),open('ck.pkl','wb'))
    if i==N: break
    b=pre(64);seen+=int(b[1].sum());P,S,v=step(P,S,b)
pickle.dump(dict(P=jax.tree.map(np.asarray,P),curve=curve,snaps=snaps,seen=seen,sec=time.time()-t0),open("pre.pkl","wb"));print("done",score(P))
