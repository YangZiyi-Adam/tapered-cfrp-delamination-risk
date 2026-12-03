import pickle,numpy as np,pandas as pd,matplotlib,warnings; matplotlib.use('Agg'); warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
exec(open('improved.py').read().split("OUT={}")[0].replace("NB=300","NB=0"))
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'mathtext.fontset':'dejavuserif'})
INK='#333333'; C86='#257de0'; C128='#f47230'
lab={'Neat CFRP 8- to 6-ply':'Neat, 8-to-6','Neat CFRP 12- to 8-ply':'Neat, 12-to-8','CFRP with rCF 8- to 6-ply':'rCF, 8-to-6',
     'CFRP with rCF 12- to 8-ply':'rCF, 12-to-8','CFRP with vCF 8- to 6-ply':'vCF, 8-to-6','CFRP with vCF 12- to 8-ply':'vCF, 12-to-8'}
order=['Neat CFRP 8- to 6-ply','Neat CFRP 12- to 8-ply','CFRP with rCF 8- to 6-ply','CFRP with rCF 12- to 8-ply','CFRP with vCF 8- to 6-ply','CFRP with vCF 12- to 8-ply']
O=pickle.load(open('improved.pkl','rb'))
DM=d[d.L<1e5]
def save(f,n): f.savefig(f'../figures/{n}.pdf',bbox_inches='tight'); f.savefig(f'../figures/{n}.png',dpi=220,bbox_inches='tight'); plt.close(f)

# Fig 1 trajectories
f,axs=plt.subplots(2,3,figsize=(7.2,4.4),sharey=True)
for k,m in enumerate(order):
    ax=axs[k%2,k//2]; g=DM[DM.mat==m]
    for (sp,sd),h in g.groupby(['spec','side']):
        h=h.sort_values('s'); ax.plot(h.s,h.L,'-o' if sd=='Top' else '--s',ms=2.2,lw=0.9,color=C86 if '8- to 6' in m else C128,alpha=.85,mfc='white' if sd=='Bottom' else None)
        ax.plot(h.s.iloc[-1],h.L.iloc[-1],'x',ms=5,mew=1.1,color=INK,zorder=5)
    for L in [1,3,5]: ax.axhline(L,color='#999',lw=0.5,ls=':')
    ax.set_title(lab[m]+f'  ({g.spec.nunique()} specimens, n = {len(g)})',fontsize=8)
    ax.set_xlim(150,2050); ax.grid(alpha=.15,lw=.4)
    if k%2==1: ax.set_xlabel('Applied stress $\\sigma$ (MPa)')
    if k//2==0: ax.set_ylabel('Delamination length $L$ (mm)')
axs[0,0].plot([],[],'-o',color='#555',ms=2.5,lw=.9,label='Top edge'); axs[0,0].plot([],[],'--s',color='#555',ms=2.5,lw=.9,mfc='white',label='Bottom edge')
axs[0,0].plot([],[],'x',color=INK,ms=5,mew=1.1,label='Dropped-ply separation'); axs[0,0].legend(frameon=False,fontsize=7,loc='upper left')
f.tight_layout(); save(f,'fig1_trajectories')

# Fig 2 framework illustration (rCF 12-8)
m='CFRP with rCF 12- to 8-ply'; g=d[d.mat==m]; grid=np.linspace(g.s.min(),g.s.max(),300); pr=ord_fit(g)
f,axs=plt.subplots(1,3,figsize=(7.2,2.5))
ax=axs[0]
gm=g[g.L<1e5]
for (sp,sd),h in gm.groupby(['spec','side']):
    h=h.sort_values('s'); ax.plot(h.s,h.L,'-',lw=.8,color='#9aa',zorder=1)
y=gm.L>=3; ax.scatter(gm.s[~y],gm.L[~y],s=8,c='#bbb',zorder=2,label='$y=0$'); ax.scatter(gm.s[y],gm.L[y],s=8,c=C86,zorder=2,label='$y=1$')
ax.axhline(3,color=INK,lw=.8,ls='--'); ax.text(400,3.4,'$L_\\mathrm{crit}=3$ mm',fontsize=7)
ax.set_xlabel('$\\sigma$ (MPa)'); ax.set_ylabel('$L$ (mm)'); ax.legend(frameon=False,fontsize=7,loc='upper left'); ax.set_title('(a) Threshold labelling',fontsize=8,loc='left')
ax=axs[1]; cm=plt.cm.Blues
for i,L in enumerate(Ls):
    p=pr(grid,L)
    if p is not None: ax.plot(grid,p,color=cm(0.3+0.7*i/9),lw=1.1)
ax.annotate('',xy=(1300,0.55),xytext=(560,0.55),arrowprops=dict(arrowstyle='->',lw=.7,color=INK)); ax.text(930,0.6,'$L_\\mathrm{crit}$: 0.2 $\\rightarrow$ 7 mm',fontsize=6.5,ha='center',bbox=dict(fc='white',ec='none',pad=.5))
ax.set_xlabel('$\\sigma$ (MPa)'); ax.set_ylabel('$\\hat P(L\\geq L_\\mathrm{crit}\\mid\\sigma)$'); ax.set_title('(b) Nested exceedance curves',fontsize=8,loc='left')
ax=axs[2]; p=pr(grid,3); ax.plot(grid,p,color=C86,lw=1.4)
for a in A:
    s=grid[np.argmax(p>=a)]; ax.plot([s,s],[0,a],color=INK,lw=.6,ls=':'); ax.plot([grid[0],s],[a,a],color=INK,lw=.6,ls=':')
    ax.text(s+20,a-0.07,f'$\\sigma_{{{int(a*100)}}}$',fontsize=7)
ax.set_xlabel('$\\sigma$ (MPa)'); ax.set_ylabel('$\\hat P(L\\geq 3\\,\\mathrm{mm}\\mid\\sigma)$'); ax.set_title('(c) Stress-at-risk indices',fontsize=8,loc='left')
f.tight_layout(); save(f,'fig2_framework')

# Fig 3-5 heatmaps
for a in A:
    V=np.full((6,10),np.nan); T=[['']*10 for _ in range(6)]
    for i,m in enumerate(order):
        for j,L in enumerate(Ls):
            v,lo,hi,_=O[('ord',m)][(a,L)]
            if np.isfinite(v): V[i,j]=v; T[i][j]=f'{v:.0f}\n[{lo:.0f}–{hi:.0f}]' if np.isfinite(lo) else f'{v:.0f}'
            elif v==np.inf: T[i][j]='$>\\sigma_\\max$'
            elif v==-np.inf: T[i][j]='$\\leq\\sigma_\\min$'
            else: T[i][j]='not\nreached'
    f,ax=plt.subplots(figsize=(7.2,3.5))
    im=ax.imshow(V,cmap='Blues',vmin=300,vmax=2000,aspect='auto')
    for i in range(6):
        for j in range(10):
            col='white' if np.isfinite(V[i,j]) and V[i,j]>1350 else INK
            parts=T[i][j].split('\n')
            if np.isfinite(V[i,j]) and len(parts)==2:
                ax.text(j,i-0.14,parts[0],ha='center',va='center',fontsize=7,color=col)
                ax.text(j,i+0.2,parts[1],ha='center',va='center',fontsize=5.4,color=col)
            else: ax.text(j,i,T[i][j],ha='center',va='center',fontsize=6.4,color=col)
    ax.set_xticks(range(10),[str(l) for l in Ls]); ax.set_yticks(range(6),[lab[m] for m in order])
    ax.set_xlabel('$L_\\mathrm{crit}$ (mm)'); ax.spines[:].set_visible(False); ax.tick_params(length=0)
    cb=f.colorbar(im,ax=ax,fraction=0.025,pad=0.01); cb.set_label(f'$\\sigma_{{{int(a*100)}}}$ (MPa)'); cb.outline.set_visible(False)
    save(f,f'fig_heatmap_sigma{int(a*100)}')

# Fig 6 sigma50 vs Lcrit
f,axs=plt.subplots(1,3,figsize=(7.2,2.5),sharey=True)
for ax,mt in zip(axs,['Neat','rCF','vCF']):
    for geo,c in [('8- to 6',C86),('12- to 8',C128)]:
        m=[x for x in order if mt in x and geo in x][0]
        xs,v,lo,hi=[],[],[],[]
        for L in Ls:
            t=O[('ord',m)][(0.5,L)]
            if np.isfinite(t[0]): xs.append(L); v.append(t[0]); lo.append(t[1]); hi.append(t[2])
        ax.fill_between(xs,lo,hi,color=c,alpha=.18,lw=0); ax.plot(xs,v,'-o',color=c,ms=3,lw=1.4,label=geo.replace('- to ','-to-'))
    ax.set_title(mt+(' (unreinforced)' if mt=='Neat' else ' interleaf'),fontsize=8); ax.set_xlabel('$L_\\mathrm{crit}$ (mm)'); ax.grid(alpha=.15,lw=.4)
axs[0].set_ylabel('$\\sigma_{50}$ (MPa)'); axs[0].legend(frameon=False,fontsize=7,title='Ply drop',title_fontsize=7)
axs[1].annotate('reached only through\ndropped-ply separation',xy=(5.5,1769),xytext=(3.2,900),fontsize=6.5,arrowprops=dict(arrowstyle='-',lw=.5,color='#666'),color='#444')
f.tight_layout(); save(f,'fig6_sigma50_trends')

# Fig 7 quantum vs ordinal sigma50 agreement
q=pickle.load(open('q_nospec.pkl','rb'))[0]
f,ax=plt.subplots(figsize=(3.4,3.2))
for a,mk in zip(A,['o','s','^']):
    x=[];y=[]
    for i,m in enumerate(mats):
        for j,L in enumerate(Ls):
            o=O[('ord',m)][(a,L)][0]; qq=q[a][i,j]
            qlc=np.isfinite(qq) and abs(qq-d[d.mat==m].s.min())<1   # left-censored: excluded
            if np.isfinite(o) and np.isfinite(qq) and not qlc: x.append(o); y.append(qq)
    x=np.array(x);y=np.array(y)
    ax.scatter(x,y,s=12,marker=mk,facecolors='none',edgecolors=[C86,'#555',C128][A.index(a)],lw=.8,label=f'$\\sigma_{{{int(a*100)}}}$ (n={len(x)}, r={np.corrcoef(x,y)[0,1]:.2f})')
ax.plot([200,2000],[200,2000],color='#999',lw=.6,ls='--'); ax.set_xlim(200,2000); ax.set_ylim(200,2000)
ax.set_xlabel('Ordinal model (MPa)'); ax.set_ylabel('Quantum-kernel benchmark (MPa)'); ax.legend(frameon=False,fontsize=6.5,loc='upper left'); ax.grid(alpha=.15,lw=.4)
f.tight_layout(); save(f,'fig7_quantum_agreement')
