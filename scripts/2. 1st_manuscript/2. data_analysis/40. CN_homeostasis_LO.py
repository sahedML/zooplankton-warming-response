#!/usr/bin/env python3
"""C:N mass ratios. Run alongside 27. sia_seston_norm.csv and 29. df_sia_mezp_norm.csv.
Requires pandas, numpy, scipy and matplotlib. Exports one PNG only.
Weekly points use available tanks and sample SD. A singleton has no SD bar.
Insets show pooled log-log fits with pointwise 95% tank-jackknife bands.
"""
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.stats import t as student
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def read(name):
    files=list(root.glob('*'+name+'*.csv'))
    if len(files)!=1: raise ValueError(f'Provide one {name} CSV alongside this script')
    return pd.read_csv(files[0]).rename(columns={'tanks':'tank'})
df=pd.concat([read('sia_seston_norm'),read('df_sia_mezp_norm')])
df['week']=df.date.str.extract(r'(\d+)')[0].astype(int)
df['group']=df['sample'].map({'seston':'POM','copepod':'Copepoda','diplostraca':'Diplostraca'})
keys=['group','treatment','week']
assert not df[keys+['tank','C:N']].isna().any().any()
assert not df.duplicated(keys+['tank']).any()

groups = ['POM', 'Copepoda', 'Diplostraca']
styles = {'ambient': ('#0072B2','o','-'), 'warm': ('#E69F00','s','--'),
          'hot': ('#D55E00','^','-.')}
summary = df.groupby(keys)['C:N'].agg(['mean','std','count']).sort_index()
paired = df.pivot(index=['treatment','tank','week'],columns='group',values='C:N').reset_index()
paired['id'] = paired.treatment + '_' + paired.tank.astype(str)


def estimate(z, group):
    """Fit log consumer C:N against log POM C:N, deleting one tank per refit."""
    x = np.log(z.POM.to_numpy())
    y = np.log(z[group].to_numpy())
    X = np.column_stack([np.ones(len(z)),x])

    def fit(mask):
        b, _, rank, _ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        if rank != 2:
            raise ValueError("Insufficient variation in POM C:N")
        return b

    b = fit(slice(None))
    loo = np.array([fit(z.id != key) for key in z.id.unique()])
    n = len(loo)
    return b, np.cov(loo.T, ddof=0)*(n-1), student.ppf(.975,n-1)


def inset(parent, group):
    ax = parent.inset_axes([.405,.505,.56,.45])
    ax.tick_params(labelsize=6.5,length=2,pad=1.5,width=.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#768593')
        spine.set_linewidth(.5)
    z = paired.dropna(subset=['POM',group])
    if not (z[['POM',group]] > 0).all().all():
        raise ValueError("Log-log fits require positive mass ratios")
    b,cov,q = estimate(z,group)
    print(group, len(z), "pairs, slope", b[1])
    u = np.linspace(np.log(z.POM.min()),np.log(z.POM.max()),150)
    A = np.column_stack([np.ones(len(u)),u])
    h = q*np.sqrt(((A@cov)*A).sum(axis=1))
    ax.set(xscale='log',yscale='log',xlim=(4.65,7.5),ylim=(3.45,12))
    ax.fill_between(np.exp(u),np.exp(A@b-h),np.exp(A@b+h),color='#dee6ee',lw=0)
    ax.plot(np.exp(u),np.exp(A@b),color='#304359',lw=1)
    for t,(color,marker,_) in styles.items():
        a = z[z.treatment==t]
        ax.scatter(a.POM,a[group],s=9,marker=marker,color=color,edgecolor='white',
                   linewidth=.3,zorder=3)
    ax.set_xlabel('POM C:N',fontsize=7,labelpad=1)
    ax.set_ylabel(group+' C:N',fontsize=7,labelpad=1)
    ax.set_xticks([5,6,7],labels=['5','6','7'])
    ax.set_yticks([4,6,8,10],labels=['4','6','8','10'])
    ax.minorticks_off()
    ax.text(.04,.96,f'Slope = {b[1]:.2f}',transform=ax.transAxes,va='top',fontsize=7)


fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ('Arial','Times New Roman','Liberation Sans') if f in fonts),'DejaVu Sans')
print('Figure font',font)
plt.rcParams.update({'font.family':font,'font.size':8,'axes.labelsize':9,
                     'axes.linewidth':.7,'axes.grid':False,'axes.spines.top':False,
                     'axes.spines.right':False,'xtick.major.size':3,'ytick.major.size':3})
fig, axes = plt.subplots(1,3,figsize=(8.25,3.55),sharey=True)
fig.subplots_adjust(left=.073,right=.986,bottom=.115,top=.775,wspace=.16)
for j,(ax,g) in enumerate(zip(axes,groups)):
    ax.set_title(g,fontsize=9.5,weight='bold',pad=7)
    ax.annotate('abc'[j],(0,1),xycoords='axes fraction',xytext=(0,5),
                textcoords='offset points',weight='bold',va='bottom',fontsize=11)
    ax.set(xlim=(.65,4.35),ylim=(3.5,10),yticks=range(4,11))
    ax.set_xticks([1,2,3,4],labels=[f'Week {i}' for i in range(1,5)])
    if j == 0:
        ax.set_ylabel('C:N mass ratio')
    for k,(t,(color,marker,ls)) in enumerate(styles.items()):
        d = summary.loc[g,t]
        x = d.index.to_numpy()+.085*(k-1)
        ax.errorbar(x,d['mean'],yerr=d['std'],marker=marker,linestyle=ls,
                    color=color,ms=4.2,mec='white',mew=.45,lw=1.1,
                    elinewidth=.8,capsize=1.8)
    if j:
        inset(ax,g)

handles = [Line2D([],[],color=c,marker=m,ls=ls,ms=5,mec='white',mew=.45,
                  lw=1.1,label=t.title()) for t,(c,m,ls) in styles.items()]
handles.append(Line2D([],[],color='#304359',lw=1,label='Pooled fit (insets)'))
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.525,.997),
           ncol=4,frameon=False,columnspacing=1.8,fontsize=9)
output = root/'CN_homeostasis_LO_1200dpi.png'
fig.savefig(output,dpi=1200,facecolor='white')
plt.close(fig)
print('Saved',output)
