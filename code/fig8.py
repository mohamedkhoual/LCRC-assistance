import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'pdf.fonttype':42})
C={'fixed':'#cf5f6b','aci':'#9a9a9a','online':'#26248a'}; LBL={'fixed':'Batch thresholds (fixed)','aci':'Episode-level ACI','online':'Online layer (Prop. 4)'}
R=pd.read_csv('res_online_rev.csv')
fig,ax=plt.subplots(1,3,figsize=(6.6,2.35),gridspec_kw={'width_ratios':[2.1,1,1]})
D=R[R.setting=='delay']; order=['immediate (x0)','observed (x1)','observed x4','observed x16','observed x64','lognormal, median 1 day','lognormal, median 7 days','lognormal, median 30 days','adversarial: LOW errors x16']
lab=['None','Observed','×4','×16','×64','LN 1 d','LN 7 d','LN 30 d','Advers.']
x=np.arange(len(order))
for i,m in enumerate(['fixed','aci','online']):
    v=[D[(D.delay==o)&(D.method==m)].under.values[0] for o in order]
    ax[0].plot(x,v,'o',ms=3.2,color=C[m],label=LBL[m],zorder=3)
ax[0].axhline(10,ls='--',lw=0.7,color='k'); ax[0].set_xticks(x); ax[0].set_xticklabels(lab,rotation=35,ha='right')
ax[0].set_ylabel('Under-assistance (%)'); ax[0].set_ylim(0,25); ax[0].set_xlabel('Label delays (deployment half)')
E=R[R.setting=='eta']
for m in ['aci','online']:
    for dl,ls,mk in [('observed (x1)','-','o'),('observed x16',':','s')]:
        s=E[(E.method==m)&(E.delay==dl)].sort_values('eta')
        ax[1].plot(s.eta,s.under,ls=ls,marker=mk,ms=2.8,lw=0.8,color=C[m])
        if m=='online': ax[2].plot(s.eta,s.exc_share2,ls=ls,marker=mk,ms=2.8,lw=0.8,color=C[m],label=('observed delays' if dl=='observed (x1)' else 'delays ×16'))
ax[1].axhline(10,ls='--',lw=0.7,color='k'); ax[1].set_xscale('log'); ax[1].set_ylim(0,25); ax[1].set_xlabel('Step size η'); ax[1].set_ylabel('Under-assistance (%)')
ax[2].set_xscale('log'); ax[2].set_xlabel('Step size η'); ax[2].set_ylabel('Updates with τ₂ ∉ [0, 1] (%)'); ax[2].set_ylim(0,100); ax[2].legend(frameon=False,loc='upper left')
for a,l in zip(ax,'abc'): a.text(-0.10 if l=='a' else -0.22,1.07,l,transform=a.transAxes,fontweight='bold',fontsize=8)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig('Fig7.pdf'); fig.savefig('Fig8.png',dpi=200)
