import warnings; warnings.filterwarnings('ignore')
exec(open('classical.py').read().split("if __name__")[0])
from sklearn.metrics import brier_score_loss, roc_auc_score
def nonmono(cur):
    c=0
    for k,(gr,p) in cur.items():
        if p is None: continue
        q=p[~np.isnan(p)]; 
        if np.max(np.maximum.accumulate(q)-q)>0.02: c+=1
    return c
def oof(cfg):
    out=[]
    for m in mats:
        g=d[d.mat==m].reset_index(drop=True); K=min(5,g.spec.nunique())
        for Lc in Ls:
            y=(g.L>=Lc).astype(int).values
            if y.min()==y.max(): continue
            p=np.full(len(g),np.nan)
            for tr,te in GroupKFold(K).split(g,y,g.spec):
                pr=fit(g.iloc[tr],Lc,cfg)
                p[te]=pr(g.s.values[te],g.side.values[te]) if pr else y[tr].mean()
            auc=roc_auc_score(y,p) if 0<y.sum()<len(y) else np.nan
            out.append((m,Lc,brier_score_loss(y,p),auc,y.sum()))
    return pd.DataFrame(out,columns=['mat','L','brier','auc','npos'])
cfgs={'raw_unscaled':dict(scale='raw',post_std=False,C=1,cw=None,agg='support'),
      'standardized_C1':dict(scale='z_then_poly',post_std=False,C=1,cw=None,agg='support'),
      'standardized_C100':dict(scale='z_then_poly',post_std=False,C=100,cw=None,agg='support')}
store={}
for k,c in cfgs.items():
    R,cur=run(c); o=oof(c); store[k]=(R,cur,o)
    nmin=sum(int(np.sum(np.abs(R[a]-np.array([d[d.mat==m].s.min() for m in mats])[:,None])<1)) for a in A)
    print(k,'| non-monotone curves:',nonmono(cur),'| σ=σmin cells:',nmin,'| OOF Brier mean %.3f AUC mean %.3f'%(o.brier.mean(),o.auc.mean()))
import pickle; pickle.dump({k:(v[0],v[2]) for k,v in store.items()},open('classical_res.pkl','wb'))
R=store['standardized_C1'][0]
for a in A:
    print('\nσ%d corrected (z,C=1)'%(a*100)); print(pd.DataFrame(np.round(R[a]),index=[m.replace('CFRP with ','').replace(' CFRP','') for m in mats],columns=Ls).to_string())
R=store['standardized_C100'][0]; print('\nC=100 vCF8-6 row:',{a:np.round(R[a][3]) for a in A})
