import jax,jax.numpy as jnp,optax,numpy as np,json,base64,time,sys
NAMES="Ana Ben Mei Tom Lin Sam".split();OBJ="kite ball hat cup bag bike".split();COL="red blue green black white pink".split()
V=["<end>"]+NAMES+OBJ+COL+"'s is what color ? . i do not know".split();ID={w:i for i,w in enumerate(V)}
import os
CTX,D,H,L=41,64,int(os.environ.get('HH',4)),3
ROPE=int(os.environ.get('ROPE',0))
rng=np.random.default_rng(7)
enc=lambda s:[ID[w] for w in s.split()]
pick=lambda xs,n=None:rng.choice(xs,n,replace=False) if n else xs[rng.integers(len(xs))]
def facts(n=None):
    n=n or rng.integers(2,4);ns=pick(NAMES,n);os=pick(OBJ,n);cs=rng.choice(COL,n)
    return [(str(a),str(o),str(c)) for a,o,c in zip(ns,os,cs)]
st=lambda F:" ".join(f"{a} 's {o} is {c} ." for a,o,c in F)
q=lambda a,o:f"what color is {a} 's {o} ?"
def unknown(F):
    if rng.random()<.5:
        return pick([n for n in NAMES if n not in [f[0] for f in F]]),pick(OBJ)      # person never mentioned
    a=F[rng.integers(len(F))];return a[0],pick([o for o in OBJ if o!=a[1]])           # person has something else
def doc():
    F=facts();s=st(F);u=rng.random()
    if u<.25: s+=" "+" ".join(q(*(unknown(F) if rng.random()<.4 else F[i][:2])) for i in rng.permutation(len(F)))      # worksheet
    elif u<.85: s+=" "+" ".join(f"{F[i][0]} 's {F[i][1]} is {F[i][2]} ." for i in rng.permutation(len(F)))
    elif u<.97: a,o,c=F[rng.integers(len(F))];s+=f" {q(a,o)} {c} ."
    else: a,o=unknown(F);s+=f" {q(a,o)} i do not know ."
    return enc(s)+[0]
def pad(x,m=None):
    t=np.zeros(CTX+1,np.int32);k=np.zeros(CTX+1,np.float32);t[:len(x)]=x;k[:len(x)]=1 if m is None else m;return t,k
def pre(B): 
    z=[pad(doc()) for _ in range(B)];return np.stack([a for a,_ in z]),np.stack([b for _,b in z])
def pa(p,a): return pad(enc(p)+enc(a)+[0],[0]*len(enc(p))+[1]*(len(enc(a))+1))
def sft(B):
    z=[]
    for _ in range(B):
        F=facts();a,o,c=F[rng.integers(len(F))];z.append(pa(st(F)+" "+q(a,o),c+" ."))
    return np.stack([a for a,_ in z]),np.stack([b for _,b in z])
def init(key):  # larger start for matrices: 0.1
    k=iter(jax.random.split(key,80));n=lambda *s,sd=.1:jax.random.normal(next(k),s)*sd
    P={"tok":n(len(V),D),"pos":n(CTX,D),"ng":jnp.ones(D),"nb":jnp.zeros(D)}
    for l in range(L):
        P.update({f"q{l}":n(D,D),f"k{l}":n(D,D),f"v{l}":n(D,D),f"o{l}":n(D,D,sd=.05),f"f{l}":n(D,4*D),f"fb{l}":jnp.zeros(4*D),f"g{l}":n(4*D,D,sd=.05),f"gb{l}":jnp.zeros(D),
          f"ag{l}":jnp.ones(D),f"ab{l}":jnp.zeros(D),f"mg{l}":jnp.ones(D),f"mb{l}":jnp.zeros(D)})
    return P
def ln(x,g,b): m=x.mean(-1,keepdims=True);return (x-m)/jnp.sqrt(((x-m)**2).mean(-1,keepdims=True)+1e-5)*g+b
ALIBI=int(os.environ.get('ALIBI',0))
def AL(T): 
    if not ALIBI: return 0.
    i=jnp.arange(T);return -jnp.array([1.,.25,.0625,0.])[:,None,None]*(i[:,None]-i[None,:])[None]
def rot(x):
    if not ROPE: return x
    n=x.shape[-1]//2;w=100.**(-jnp.arange(n)/n);a=jnp.arange(x.shape[-2])[:,None]*w;c,s=jnp.cos(a),jnp.sin(a);u,v=x[...,:n],x[...,n:]
    return jnp.concatenate([u*c-v*s,u*s+v*c],-1)
def fwd(P,t):
    B,T=t.shape;x=P["tok"][t] if ROPE else P["tok"][t]+P["pos"][:T];M=jnp.tril(jnp.ones((T,T)))
    for l in range(L):
        h=ln(x,P[f"ag{l}"],P[f"ab{l}"]);s=lambda w:(h@P[w]).reshape(B,T,H,D//H).transpose(0,2,1,3)
        a=rot(s(f"q{l}"))@rot(s(f"k{l}")).transpose(0,1,3,2)/jnp.sqrt(D//H);a=jax.nn.softmax(jnp.where(M==0,-1e9,a+AL(T)),-1)
        x=x+(a@s(f"v{l}")).transpose(0,2,1,3).reshape(B,T,D)@P[f"o{l}"]
        h=ln(x,P[f"mg{l}"],P[f"mb{l}"]);x=x+jax.nn.relu(h@P[f"f{l}"]+P[f"fb{l}"])@P[f"g{l}"]+P[f"gb{l}"]
    return ln(x,P["ng"],P["nb"])@P["tok"].T
def lp(P,t): return jnp.take_along_axis(jax.nn.log_softmax(fwd(P,t[:,:-1])),t[:,1:,None],-1)[...,0]
def ce(P,b): t,m=b;return -(lp(P,t)*m[:,1:]).sum()/m[:,1:].sum()
def trainer(loss,lr,steps):
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(optax.join_schedules([optax.linear_schedule(0,lr,min(100,steps//10)),optax.linear_schedule(lr,lr*.03,int(steps*.25))],[int(steps*.75)]) if 0 else (lambda i: lr*jnp.minimum(1.,i/min(100,steps//10))*jnp.clip((steps-i)/(steps*.25),.03,1.)),weight_decay=.01))
    @jax.jit
    def step(P,S,b): v,g=jax.value_and_grad(loss)(P,b);u,S=opt.update(g,S,P);return optax.apply_updates(P,u),S,v
    return opt,step
fj=jax.jit(fwd)
def gen(P,prompts,n=10,temp=0,key=0):
    X=[enc(p) for p in prompts];r=np.random.default_rng(key);done=[False]*len(X);o=[[] for _ in X]
    for _ in range(n):
        t=np.zeros((len(X),CTX),np.int32)
        for i,x in enumerate(X): t[i,:len(x)]=x
        z=np.asarray(fj(P,t))
        for i,x in enumerate(X):
            if done[i] or len(x)>=CTX: continue
            y=z[i,len(x)-1]
            if temp: p=np.exp((y-y.max())/temp);w=int(r.choice(len(V),p=p/p.sum()))
            else: w=int(y.argmax())
            if w==0: done[i]=True;o[i].append("<end>");continue
            x.append(w);o[i].append(V[w])
    return [" ".join(a) for a in o]
ev=np.random.default_rng(999)
def evalset(n=1000):
    global rng;s=rng;rng=ev;A=[];U=[]
    for _ in range(n):
        F=facts();a,o,c=F[rng.integers(len(F))];A.append((st(F)+" "+q(a,o),c));F=facts();a,o=unknown(F);U.append(st(F)+" "+q(a,o))
    rng=s;return A,U
A,U=evalset()
def score(P,n=1000):
    g=gen(P,[a for a,_ in A[:n]],5);h=gen(P,U[:n],5)
    f=lambda s:"idk" if s.startswith("i do not know") else "color" if s.split()[0] in COL else "other"
    return dict(right=sum(x.startswith(c+" .") for x,(_,c) in zip(g,A))/n,ans_idk=sum(f(x)=="idk" for x in g)/n,ans_other=sum(f(x)=="other" for x in g)/n,
        unk_idk=sum(f(x)=="idk" for x in h)/n,unk_made=sum(f(x)=="color" for x in h)/n,unk_other=sum(f(x)=="other" for x in h)/n)
