"""Run beside both CSVs with pandas, numpy and scipy. Only selected responses
receive post hoc tests. The tank check uses the previous mixed-design approach
on the log1p scale, with a separate pooled variance for each contrast."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import t, f
root=Path(__file__).resolve().parent
path=root/'4. biotic(2).csv'
if not path.exists(): path=root/'4. biotic.csv'
try: data=pd.read_csv(path,encoding='utf-8-sig')
except UnicodeDecodeError: data=pd.read_csv(path,encoding='latin1')
stats=pd.read_csv(root/'12. category_stats.csv')
selected=stats[stats['p (Holm-adjusted)']<.05]
assert selected[['Taxon','Response']].values.tolist()==[['Daphnia','Biomass']]
x=data[data.category=='Daphnia'].pivot(index=['treatment','tanks'],columns='date',values='biomass (µg/L)')
x=x[[f'week {i}' for i in range(1,5)]]
assert x.shape==(9,4) and x.notna().all().all() and (x.groupby(level=0).size()==3).all()
means=x.groupby(level=0).mean()
y=np.log1p(means.to_numpy())
z=y-y.mean(axis=1,keepdims=True)
s=np.cov(z.T)
F=3*np.sum(z.mean(0)**2)/np.trace(s)
eps=np.trace(s)**2/(3*np.trace(s@s))
print('Reconstructed F, GG df and p:',F,3*eps,6*eps,f.sf(F,3*eps,6*eps))
assert round(F,2)==selected.F.iloc[0]
rows=[]
for method,values,df,unit in [('Treatment means',y,2,'ln(1 + biomass in µg/L)'),('Tanks adjusted for treatment',np.log1p(x.to_numpy()),6,'ln(1 + biomass in µg/L)')]:
    family=[]
    for i,j in combinations(range(4),2):
        d=values[:,j]-values[:,i]
        residual=d-d.mean() if df==2 else d-pd.Series(d,index=x.index).groupby(level=0).transform('mean').to_numpy()
        se=np.sqrt(residual@residual/df/len(d))
        stat=d.mean()/se
        family.append(dict(Taxon='Daphnia',Response='Biomass',Method=method,Scale=unit,
            Later_week=j+1,Earlier_week=i+1,Later_minus_earlier=d.mean(),SE=se,t=stat,df=df,p_raw=2*t.sf(abs(stat),df)))
    adj=0
    for rank,row in enumerate(sorted(family,key=lambda a:a['p_raw'])):
        adj=min(1,max(adj,(6-rank)*row['p_raw']))
        row.update(p_Holm=adj,Significant=adj<.05)
    rows.extend(family)
out=pd.DataFrame(rows)
print(x.mean(),out.iloc[:,4:].to_string(index=False))
out.to_csv(root/'Daphnia_biomass_posthoc.csv',index=False,encoding='utf-8-sig')
