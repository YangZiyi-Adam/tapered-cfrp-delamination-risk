import pandas as pd, numpy as np, sys
raw=pd.read_excel(sys.argv[1],header=None)
rows=[]
for c in range(0,raw.shape[1],2):
    lab=str(raw.iat[1,c]).strip(); mat=None
    j=c
    while j>=0 and (pd.isna(raw.iat[0,j])): j-=1
    mat=str(raw.iat[0,j]).split(';')[0]
    spec,side=lab.rsplit(' ',1)
    for r in range(3,raw.shape[0]):
        s,L=raw.iat[r,c],raw.iat[r,c+1]
        if pd.notna(s) and pd.notna(L): rows.append((mat,spec,side,r-3,float(s),float(L)))
df=pd.DataFrame(rows,columns=['mat','spec','side','idx','s','L'])
df.to_csv('../data/observations_measured.csv',index=False)
print(len(df)); print(df.groupby('mat').agg(n=('s','size'),nspec=('spec','nunique'),smin=('s','min'),smax=('s','max'),Lmax=('L','max')))
print(raw.iloc[0].dropna().tolist())
# non-monotone sequences
for (sp,sd),g in df.groupby(['spec','side']):
    g=g.sort_values('idx')
    ds=np.diff(g.s.values); dL=np.diff(g.L.values)
    if (ds<0).any() or (dL<-0.05).any():
        print('NONMONO',sp,sd,list(zip(g.s,g.L.round(2))))
# duplicate stress with different L across sides fine; zero L
print((df.L==0).sum(),'zeros')
