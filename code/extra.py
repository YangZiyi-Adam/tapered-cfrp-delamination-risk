import warnings; warnings.filterwarnings('ignore')
exec(open('improved.py').read().split("OUT={}")[0].replace("NB=300","NB=0"))
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, roc_auc_score
import pickle
# ordinal OOF
rows=[]
for m in mats:
    g=d[d.mat==m].reset_index(drop=True); K=min(5,g.spec.nunique())
    P_={L:np.full(len(g),np.nan) for L in Ls}
    for tr,te in GroupKFold(K).split(g,groups=g.spec):
        gt=g.iloc[tr]; pr=ord_fit(gt)
        for L in Ls:
            p=pr(g.s.values[te],L)
            P_[L][te]=p if p is not None else float((gt.L>=L).mean())
    for L in Ls:
        y=(g.L>=L).astype(int).values
        if y.min()==y.max(): continue
        rows.append((m,L,brier_score_loss(y,P_[L]),roc_auc_score(y,P_[L]),y.sum(),len(y)))
ordoof=pd.DataFrame(rows,columns=['mat','L','brier','auc','npos','n'])
cr=pickle.load(open('classical_res.pkl','rb')); q=pickle.load(open('q_nospec.pkl','rb'))[1]; qs=pickle.load(open('q_spec.pkl','rb'))[1]
lg=cr['standardized_C1'][1]; raw=cr['raw_unscaled'][1]
key=['mat','L']
M=ordoof.merge(lg,on=key,suffixes=('_ord','_log')).merge(q.rename(columns={'brier':'brier_q','auc':'auc_q'}),on=key).merge(qs.rename(columns={'brier':'brier_qs','auc':'auc_qs'}),on=key)
print(len(M),'common cells')
print(M[['brier_ord','brier_log','brier_q','brier_qs','auc_ord','auc_log','auc_q','auc_qs']].mean().round(3))
M['matshort']=M.mat
print(M.groupby('mat')[['brier_ord','brier_log','brier_q','auc_ord','auc_log','auc_q']].mean().round(3))
# by threshold regime
M['reg']=pd.cut(M.L,[0,1.5,4.5,8],labels=['small','mid','large'])
print(M.groupby('reg')[['brier_ord','brier_log','brier_q']].mean().round(3))
pickle.dump(M,open('oof_all.pkl','wb'))
# Eq.6 violations for per-threshold logistic (standardized) and ordinal
exec(open('classical.py').read().split("if __name__")[0])
cfg=dict(scale='z_then_poly',post_std=False,C=1,cw=None,agg='support')
tot=0;mx=0
for m in mats:
    g=d[d.mat==m]; grid=np.linspace(g.s.min(),g.s.max(),220); Pc={L:curve(g,L,cfg,grid) for L in Ls}
    for a,b in zip(Ls[:-1],Ls[1:]):
        if Pc[a] is not None and Pc[b] is not None:
            diff=Pc[b]-Pc[a]; tot+=np.sum(diff>1e-3); mx=max(mx,diff.max())
print('per-threshold logistic Eq6 violating grid pts',tot,'max excess',round(mx,3))
