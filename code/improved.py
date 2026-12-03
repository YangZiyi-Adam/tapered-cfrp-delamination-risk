import pandas as pd, numpy as np, warnings, pickle; warnings.filterwarnings('ignore')
from scipy.optimize import minimize
from scipy.special import expit
exec(open('paper_vals.py').read())
d=pd.read_csv('../data/observations_with_separation.csv'); Ls=[0.2,0.5,0.8,1,2,3,4,5,6,7]; A=[0.1,0.5,0.9]
rng=np.random.default_rng(1); NB=300

# ---------- ordinal cumulative logit: P(L>=Lc|s)=expit(f(s)-theta_c), theta increasing ----------
def ord_fit(g,lam=1.0):
    mu,sd=g.s.mean(),g.s.std(); z=(g.s.values-mu)/sd
    X=np.c_[z,z**2,z**3,(g.side.values=='Top')-0.5]
    Lc=[l for l in Ls if (g.L>=l).any() and (g.L<l).any()]
    Y=np.array([(g.L.values>=l) for l in Lc]).T.astype(float)
    def unpack(w):
        b=w[:4]; t=np.cumsum(np.r_[w[4],np.exp(w[5:])]); return b,t
    def nll(w):
        b,t=unpack(w); eta=X@b; Z=eta[:,None]-t[None,:]
        return -np.sum(Y*Z-np.logaddexp(0,Z))+lam*np.sum(b[1:3]**2)+lam*b[0]**2*0.01
    w0=np.r_[1,0,0,0,-1,np.zeros(len(Lc)-1)-1]
    r=minimize(nll,w0,method='L-BFGS-B'); b,t=unpack(r.x)
    def pred(s,Lval):
        if Lval not in Lc: return None
        zz=(s-mu)/sd; eta=np.c_[zz,zz**2,zz**3,np.zeros(len(s))]@b
        return expit(eta-t[Lc.index(Lval)])
    return pred
def cross(grid,p,a):
    if p is None: return np.nan
    if p[0]>=a: return -np.inf          # 低于σmin即已达到：左删失
    k=np.where((p[:-1]<a)&(p[1:]>=a))[0]
    if not len(k): return np.inf         # 观测范围内未达到：右删失
    k=k[0]; return grid[k]+(a-p[k])/(p[k+1]-p[k])*(grid[k+1]-grid[k])
def ord_table(g,grid):
    pr=ord_fit(g); return {(a,L):cross(grid,pr(grid,L),a) for a in A for L in Ls}

# ---------- interval-censored Weibull for stress at first exceedance of Lc ----------
def intervals(g,Lc):
    rows=[]
    for (sp,sd),h in g.groupby(['spec','side']):
        h=h.sort_values(['s','idx']); s=h.s.values; L=np.maximum.accumulate(h.L.values)
        k=np.where(L>=Lc)[0]
        if len(k): k=k[0]; lo=0.0 if k==0 else s[k-1]; rows.append((sp,min(lo,s[k]*0.999),s[k]))
        else: rows.append((sp,s[-1],np.inf))
    return pd.DataFrame(rows,columns=['spec','lo','hi'])
def weib_fit(iv):
    lo,hi=iv.lo.values,iv.hi.values
    if np.isinf(hi).all(): return None
    def S(x,k,lam): return np.where(np.isinf(x),0.0,np.exp(-(x/lam)**k))
    def nll(w):
        k,lam=np.exp(w); pr=S(lo,k,lam)-S(hi,k,lam); return -np.sum(np.log(np.clip(pr,1e-300,1)))
    fin=hi[np.isfinite(hi)]; r=minimize(nll,[np.log(5),np.log(np.median(fin))],method='Nelder-Mead',options={'maxiter':4000})
    return np.exp(r.x)
def weib_q(par,a): k,lam=par; return lam*(-np.log(1-a))**(1/k)
def surv_table(g):
    out={}
    for L in Ls:
        iv=intervals(g,L); par=weib_fit(iv); smax=g.s.max()
        for a in A:
            v=np.nan if par is None else weib_q(par,a)
            out[(a,L)]=v if (par is not None and v<=smax) else np.inf   # beyond tested range → right-censored
        out[('n_event',L)]=int(np.isfinite(iv.hi).sum()); out[('n_unit',L)]=len(iv)
    return out

def boot(g,fn,grid=None):
    specs=g.spec.unique(); B=[]
    for _ in range(NB):
        pick=rng.choice(specs,len(specs)); gb=pd.concat([g[g.spec==s].assign(spec=f'{s}_{i}') for i,s in enumerate(pick)])
        try: B.append(fn(gb) if grid is None else fn(gb,grid))
        except Exception: pass
    return B
def summarize(pt,B):
    res={}
    for key,v in pt.items():
        if key[0] not in A: continue
        bs=np.array([b[key] for b in B]); fin=bs[np.isfinite(bs)]
        res[key]=(v, np.percentile(fin,2.5) if len(fin)>=0.5*len(bs) else np.nan,
                     np.percentile(fin,97.5) if len(fin)>=0.5*len(bs) else np.nan, np.mean(np.isfinite(bs)))
    return res
OUT={}
for m in mats:
    g=d[d.mat==m]; grid=np.linspace(g.s.min(),g.s.max(),220)
    pt=ord_table(g,grid); OUT[('ord',m)]=summarize(pt,boot(g,ord_table,grid))
    ps=surv_table(g); OUT[('surv',m)]=summarize(ps,boot(g,surv_table)); OUT[('surv_n',m)]={k:v for k,v in ps.items() if k[0] in('n_event','n_unit')}
    print('done',m,flush=True)
pickle.dump(OUT,open('improved.pkl','wb'))
