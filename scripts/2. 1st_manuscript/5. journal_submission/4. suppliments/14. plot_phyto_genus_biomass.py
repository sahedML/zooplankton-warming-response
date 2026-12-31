import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from pathlib import Path

folder = Path(__file__).resolve().parent
raw = pd.read_excel(folder / '1. Final Microphytoplankton.xlsx')
b = 'Total Carbon (µg C/L)'
order = ['Planktothrix','Centric_diatom','Dolichospermum','Scenedesmus','Microcystis','Pandorina','Oocystis','Closterium','Coelastrum','Pediastrum','Others']
colors = dict(zip(order,['#D55E00','#56B4E9','#E69F00','#009E73','#882255','#CC79A7','#0072B2','#704C78','#55B89B','#A4D9C6','#A6A6A6']))
raw['Group'] = raw.Genera.where(raw.Genera.isin(order[:-1]),'Others')
# Missing genera within sampled tanks are treated as absent (zero biomass).
tank = raw.groupby(['Treatment','Day','Tank','Group'])[b].sum().unstack(fill_value=0).reindex(columns=order,fill_value=0)
mean = tank.groupby(level=['Treatment','Day']).mean()
std = tank.sum(axis=1).groupby(level=['Treatment','Day']).std()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.linewidth':0.9,'svg.fonttype':'none'})
fig, axes = plt.subplots(1,3,figsize=(17,8.2),sharey=True)
fig.subplots_adjust(left=.085,right=.825,bottom=.115,top=.89,wspace=.035)
for i,(ax,t,title) in enumerate(zip(axes,['(+0°C)','(+2°C)','(+4°C)'],['Control: +0°C','Warm: +2°C','Hot: +4°C'])):
    m=mean.loc[t]; days=m.index.to_numpy(); bottom=np.zeros(len(m))
    for g in reversed(order):
        ax.bar(days,m[g],bottom=bottom,width=1.48,color=colors[g],linewidth=0)
        bottom+=m[g].to_numpy()
    ax.errorbar(days,bottom,yerr=std.loc[t].reindex(m.index),fmt='none',ecolor='black',elinewidth=1.5,capsize=2,capthick=1.5)
    ax.set_xticks(days); ax.set_xlim(0,27); ax.set_ylim(-80,1730); ax.set_yticks([0,500,1000,1500]); ax.tick_params(axis='both',length=5,labelsize=12)
    if i: ax.tick_params(axis='y',left=False,labelleft=False)
    ax.add_patch(Rectangle((0,1),1,.073,transform=ax.transAxes,facecolor='#d9d9d9',edgecolor='#333333',linewidth=.9,clip_on=False))
    ax.text(.5,1.0365,title,transform=ax.transAxes,ha='center',va='center',fontsize=15)
    for spine in ax.spines.values(): spine.set_color('#333333')
axes[0].set_ylabel('Microphytoplankton biomass (µg C L⁻¹)',fontsize=15)
fig.supxlabel('Day',x=(.085+.825)/2,y=.045,fontsize=15)
handles=[Patch(facecolor=colors[g],label=g.replace('_',' ')) for g in order]
leg=fig.legend(handles=handles,title='Genus',loc='center left',bbox_to_anchor=(.835,.51),frameon=False,fontsize=12,title_fontsize=15,handlelength=1.9,handleheight=1.6,labelspacing=.25,borderaxespad=0)
for txt,g in zip(leg.get_texts(),order):
    if g not in ['Others','Centric_diatom']: txt.set_fontstyle('italic')
fig.savefig(folder/'Microphytoplankton_biomass_composition_colorblind_1200dpi.png', dpi=1200, facecolor='white', bbox_inches='tight', pad_inches=.12)
plt.show()
