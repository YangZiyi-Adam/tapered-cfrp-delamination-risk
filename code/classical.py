import pandas as pd, numpy as np, warnings, itertools; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
exec(open('paper_vals.py').read())
d=pd.read_csv('../data/observations_with_separation.csv'); Ls=[0.2,0.5,0.8,1,2,3,4,5,6,7]; A=[0.1,0.5,0.9]

def feats(s,side,scale,ref):
    if scale=='z_then_poly':
        z=(s-ref[0])/ref[1]; F=np.c_[z,z**2,z**3]
    elif scale=='k':
        z=s/1000; F=np.c_[z,z**2,z**3]
    else:
        F=np.c_[s,s**2,s**3]
    return np.c_[F,(side=='Top').astype(float),(side=='Bottom').astype(float)]

def fit(g,Lc,cfg):
    y=(g.L>=Lc).astype(int).values
    if y.min()==y.max(): return None
    ref=(g.s.mean(),g.s.std())
    F=feats(g.s.values,g.side.values,cfg['scale'],ref)
    sc=StandardScaler().fit(F) if cfg['post_std'] else None
    Fx=sc.transform(F) if sc else F
    m=LogisticRegression(C=cfg['C'],max_iter=20000,class_weight=cfg['cw']).fit(Fx,y)
    def pred(s,side):
        F2=feats(s,side,cfg['scale'],ref); F2=sc.transform(F2) if sc else F2
        return m.predict_proba(F2)[:,1]
    return pred

def curve(g,Lc,cfg,grid):
    pr=fit(g,Lc,cfg)
    if pr is None: return None
    if cfg['agg']=='support':
        D=0.02*(g.s.max()-g.s.min()); P=np.zeros(len(grid)); W=np.zeros(len(grid))
        for (sp,sd),h in g.groupby(['spec','side']):
            msk=(grid>=h.s.min()-D)&(grid<=h.s.max()+D)
            P[msk]+=pr(grid[msk],np.array([sd]*msk.sum())); W[msk]+=1
        with np.errstate(invalid='ignore'): return np.where(W>0,P/np.maximum(W,1),np.nan)
    return np.mean([pr(grid,np.array([sd]*len(grid))) for sd in ['Top','Bottom']],0)

def sa(grid,p,a,mode='paper'):
    if p is None: return np.nan
    ok=~np.isnan(p); g_,p_=grid[ok],p[ok]
    if p_[0]>=a: return g_[0]
    i=np.where((p_[:-1]<a)&(p_[1:]>=a))[0]
    if len(i)==0: return np.nan
    i=i[0]; return g_[i]+(a-p_[i])/(p_[i+1]-p_[i])*(g_[i+1]-g_[i])

def run(cfg):
    R={a:np.full((6,10),np.nan) for a in A}; curves={}
    for i,m in enumerate(mats):
        g=d[d.mat==m]; grid=np.linspace(g.s.min(),g.s.max(),220)
        for j,Lc in enumerate(Ls):
            p=curve(g,Lc,cfg,grid); curves[(m,Lc)]=(grid,p)
            for a in A: R[a][i,j]=sa(grid,p,a)
    return R,curves

def score(R):
    err=[];mis=0
    for a in A:
        x,y=R[int(a*100)] if False else R[a],P[int(round(a*100))]
        both=~np.isnan(x)&~np.isnan(y); err+=list(np.abs(x-y)[both]); mis+=np.sum(np.isnan(x)!=np.isnan(y))
    err=np.array(err); return np.median(err),np.mean(err<15),mis
if __name__=='__main__':
    res=[]
    for scale,post,C,cw,agg in itertools.product(['raw','k','z_then_poly'],[True,False],[0.01,0.1,1,10,100,1e4],[None,'balanced'],['support','side']):
        cfg=dict(scale=scale,post_std=post,C=C,cw=cw,agg=agg)
        R,_=run(cfg); res.append((*score(R),cfg))
    res.sort(key=lambda r:(-r[1],r[0]))
    for r in res[:12]: print(np.round(r[0],1),np.round(r[1],3),r[2],r[3])
