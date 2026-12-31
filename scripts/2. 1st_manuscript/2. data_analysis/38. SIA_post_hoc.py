"""Run next to both input CSVs with pandas, numpy and scipy.
Mixed ANOVA uses complete tanks and observed group weights (as in Pingouin).
GG epsilon uses the within-treatment residual covariance. Each paired contrast
uses its own variance pooled within treatment, without assuming sphericity.
Primary analyses use complete tanks. Available-case analyses are exploratory
and may compare different tank subsets across weeks. No missing-value imputation.
Holm families are defined per isotope, sample group, dataset and contrast type.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import f,t

root=Path(__file__).resolve().parent
data=pd.concat([pd.read_csv(root/'1. sia_seston_norm.csv').rename(columns={'tank':'tanks'}),
                pd.read_csv(root/'2. df_sia_mezp_norm.csv')],ignore_index=True)
groups=['ambient','warm','hot']
weeks=[f'week {i}' for i in range(1,5)]
pairs=list(combinations(range(4),2))
anova=[]
contrasts=[]
def test_family(rows):
    order=np.argsort([r['p_raw'] for r in rows])
    adj=0
    for rank,k in enumerate(order):
        r=rows[k]
        adj=min(1.,max(adj,r['p_raw']*(len(rows)-rank)))
        r.update(p_Holm=adj,Significant=adj<.05)
    contrasts.extend(rows)

def compare(y,detail,kind,rows):
    cells=[y.loc[g].dropna().to_numpy() for g in groups]
    n=np.array(list(map(len,cells)))
    if min(n)<1 or sum(n)<=3:
        raise ValueError('Insufficient tanks')
    means=np.array([v.mean() for v in cells])
    df=n.sum()-3
    var=sum(((v-v.mean())**2).sum() for v in cells)/df
    for a,b in ([(None,None)] if kind=='Week' else combinations(range(3),2)):
        if a is None:
            weights=n/n.sum()
            label='All treatments'
        else:
            weights=np.eye(3)[a]-np.eye(3)[b]
            label=groups[a].title()+' minus '+groups[b].title()
        estimate=weights@means
        se=np.sqrt(var*(weights**2/n).sum())
        stat=estimate/se
        rows.append(dict(**meta,Dataset=dataset,Interpretation=('Exploratory' if dataset=='Available' or (week_gg if kind=='Week' else int_gg)>=.05 else 'Primary'),Family=kind,Weeks=detail,Treatments=label,
                         n_Ambient=n[0],n_Warm=n[1],n_Hot=n[2],Estimate_per_mille=estimate,
                         SE=se,t=stat,df=df,p_raw=2*t.sf(abs(stat),df)))

for sample,name in [('seston','POM'),('copepod','Copepoda'),('diplostraca','Diplostraca')]:
    for col,iso in [('d13C','δ¹³C'),('d15N','δ¹⁵N')]:
        meta=dict(Group=name,Isotope=iso)
        wide=data[data['sample']==sample].pivot(index=['treatment','tanks'],columns='date',values=col)[weeks]
        full=wide.dropna()
        x=full.values
        n=len(x)
        df=n-3
        cell=full.groupby(level=0).transform('mean').values
        gm=cell.mean(1,keepdims=True)
        tm=x.mean(0)
        err=x-cell-x.mean(1,keepdims=True)+gm
        cov=err.T@err
        eps=np.clip(np.trace(cov)**2/(3*np.trace(cov@cov)),1/3,1)
        mse=(err**2).sum()/(3*df)
        between=4*((x.mean(1,keepdims=True)-gm)**2).sum()/df
        for effect,ss,d1,d2,ms,e in [
            ('Treatment',4*((gm-x.mean())**2).sum(),2,df,between,1),
            ('Week',n*((tm-x.mean())**2).sum(),3,3*df,mse,eps),
            ('Treatment x Week',((cell-gm-tm+x.mean())**2).sum(),6,3*df,mse,eps)]:
            stat=ss/d1/ms
            p=f.sf(stat,d1,d2)
            gg=f.sf(stat,d1*e,d2*e)
            anova.append(dict(**meta,Tanks=n,Effect=effect,df1=d1,df2=d2,F=stat,p_raw=p,
                              GG_multiplier=e,df1_used=d1*e,df2_used=d2*e,p_used=gg))
            if effect=='Week':
                week_raw,week_gg=p,gg
            if effect=='Treatment x Week':
                int_raw,int_gg=p,gg
        for dataset,w in [('Complete',full),('Available',wide)]:
            if dataset=='Available' and len(full)==len(wide):
                continue
            if week_raw<.05:
                rows=[]
                for i,j in pairs:
                    compare(w.iloc[:,j]-w.iloc[:,i],f'W{j+1} minus W{i+1}','Week',rows)
                test_family(rows)
            # Follow up interactions flagged in the supplied uncorrected table.
            # Exploratory when the GG-adjusted interaction misses alpha.
            if int_raw<.05:
                rows=[]
                for i in range(4):
                    compare(w.iloc[:,i],f'W{i+1}','Treatment within week',rows)
                test_family(rows)
                rows=[]
                for i,j in pairs:
                    compare(w.iloc[:,j]-w.iloc[:,i],f'W{j+1} minus W{i+1}','Difference in changes',rows)
                test_family(rows)

def save(records,file):
    frame=pd.DataFrame(records)
    for c in frame.select_dtypes(include='float'):
        frame[c]=frame[c].map(lambda v: '<0.001' if c.startswith('p_') and v<.001 else f'{v:.3f}')
    frame.to_csv(root/file,index=False,encoding='utf-8-sig')

save(anova,'SIA_ANOVA_check.csv')
save([r for r in contrasts if r['Family']=='Week'],'SIA_week_posthoc.csv')
save([r for r in contrasts if r['Family']!='Week'],'SIA_interaction_posthoc.csv')
