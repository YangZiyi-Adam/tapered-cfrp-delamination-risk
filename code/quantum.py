import pandas as pd, numpy as np, warnings, itertools, sys, pickle; warnings.filterwarnings('ignore')
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
exec(open('paper_vals.py').read())
d=pd.read_csv('../data/observations_with_separation.csv'); Ls=[0.2,0.5,0.8,1,2,3,4,5,6,7]; A=[0.1,0.5,0.9]
I2=np.eye(2)
def ry(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-s],[s,c]])
def rz(t): return np.diag([np.exp(-1j*t/2),np.exp(1j*t/2)])
def states(U,alpha,reps):
    n=U.shape[1]; dim=2**n
    bits=((np.arange(dim)[:,None]>>(n-1-np.arange(n)))&1)
    cz=np.ones(dim)
    for q in range(n-1): cz*=np.where(bits[:,q]&bits[:,q+1],-1,1)
    out=np.zeros((len(U),dim),complex)
    for k,u in enumerate(U):
        psi=np.zeros(dim,complex); psi[0]=1
        for _ in range(reps):
            Ry=np.array([[1]]); Rz=np.array([[1]])
            for j in range(n): Ry=np.kron(Ry,ry(alpha*np.pi*u[j])); Rz=np.kron(Rz,rz(alpha*np.pi*u[j]))
            psi=Rz@(cz*(Ry@psi))
        out[k]=psi
    return out
def K(Sa,Sb): return 0.98*np.abs(Sa.conj()@Sb.T)**2+0.02
def encode(g,specs,smin,smax,use_spec):
    z=(g.s.values-smin)/(smax-smin)
    side=(g.side.values=='Top').astype(float)
    if use_spec:
        idx=np.array([list(specs).index(s) for s in g.spec]); th=2*np.pi*idx/len(specs)
        return np.c_[z,(np.cos(th)+1)/2,(np.sin(th)+1)/2,side]
    return np.c_[z,side]
GRID=list(itertools.product([0.55,0.70,0.85],[1,2,3],[0.8,2.0,5.0]))
def fit_eval(g,specs,use_spec,y,tr,te,alpha,reps,C,calib):
    # min-max scaling parameters are estimated from the training partition only
    smin,smax=g.s.values[tr].min(),g.s.values[tr].max()
    U=encode(g,specs,smin,smax,use_spec)
    S=states(U,alpha,reps); Ktr=K(S[tr],S[tr]); Kte=K(S[te],S[tr])
    m=SVC(kernel='precomputed',C=C,class_weight='balanced',probability=True,random_state=0).fit(Ktr,y[tr])
    def pred_df(gg): return m.predict_proba(K(states(encode(gg,specs,smin,smax,use_spec),alpha,reps),S[tr]))[:,1]
    return m.predict_proba(Kte)[:,1], pred_df
def select(g,specs,use_spec,y,tr,calib):
    best=None; gtr=g.spec.values[tr]; Kin=min(5,len(set(gtr)))
    for a,r,C in GRID:
        ps=np.full(len(tr),np.nan)
        for itr,ite in GroupKFold(Kin).split(tr,groups=gtr):
            if y[tr][itr].min()==y[tr][itr].max(): ps[ite]=y[tr][itr].mean(); continue
            ps[ite],_=fit_eval(g,specs,use_spec,y,tr[itr],tr[ite],a,r,C,calib)
        b=brier_score_loss(y[tr],ps)
        if best is None or b<best[0]: best=(b,a,r,C)
    return best[1:]
def run(use_spec,calib='svc',mats_=mats,Ls_=Ls):
    R={a:np.full((6,10),np.nan) for a in A}; ev=[]
    for i,m in enumerate(mats):
        if m not in mats_: continue
        g=d[d.mat==m].reset_index(drop=True); specs=sorted(g.spec.unique())
        smin,smax=g.s.min(),g.s.max(); Kf=min(5,len(specs))
        grid=np.linspace(smin,smax,220); D=0.02*(smax-smin)
        for j,Lc in enumerate(Ls):
            if Lc not in Ls_: continue
            y=(g.L>=Lc).astype(int).values
            if y.min()==y.max(): continue
            # outer nested OOF
            p=np.full(len(g),np.nan)
            for tr,te in GroupKFold(Kf).split(g,y,g.spec):
                if y[tr].min()==y[tr].max(): p[te]=y[tr].mean(); continue
                a,r,C=select(g,specs,use_spec,y,tr,calib)
                p[te],_=fit_eval(g,specs,use_spec,y,tr,te,a,r,C,calib)
            auc=roc_auc_score(y,p) if 0<y.sum()<len(y) else np.nan
            ev.append((m,Lc,brier_score_loss(y,p),auc))
            # final curve on all data
            alltr=np.arange(len(g)); a,r,C=select(g,specs,use_spec,y,alltr,calib)
            _,pred=fit_eval(g,specs,use_spec,y,alltr,alltr[:1],a,r,C,calib)
            P=np.zeros(len(grid)); W=np.zeros(len(grid))
            for (sp,sd),h in g.groupby(['spec','side']):
                msk=(grid>=h.s.min()-D)&(grid<=h.s.max()+D)
                if not msk.any(): continue
                gg=pd.DataFrame({'s':grid[msk],'side':sd,'spec':sp})
                P[msk]+=pred(gg); W[msk]+=1
            pc=np.where(W>0,P/np.maximum(W,1),np.nan)
            for a_ in A:
                q=pc[~np.isnan(pc)]; gq=grid[~np.isnan(pc)]
                if q[0]>=a_: R[a_][i,j]=gq[0]; continue
                k=np.where((q[:-1]<a_)&(q[1:]>=a_))[0]
                if len(k): k=k[0]; R[a_][i,j]=gq[k]+(a_-q[k])/(q[k+1]-q[k])*(gq[k+1]-gq[k])
            print(m,Lc,'p@σmin=%.2f'%pc[0],'brier=%.3f'%ev[-1][2],flush=True)
    return R,pd.DataFrame(ev,columns=['mat','L','brier','auc'])
if __name__=='__main__':
    use=sys.argv[1]=='spec'
    R,ev=run(use); pickle.dump((R,ev),open(f'q_{sys.argv[1]}.pkl','wb'))
