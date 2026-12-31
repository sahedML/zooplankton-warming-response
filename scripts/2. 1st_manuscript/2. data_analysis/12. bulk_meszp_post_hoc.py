"""Balanced mixed ANOVA and treatment-adjusted paired week contrasts.
Run alongside 1. rm_anova_bulk.csv with Python, pandas, numpy and scipy.
Each pair uses its own error variance, estimated from tank changes within
treatments. Equal treatment weights. Holm adjustment within each response.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

root = Path(__file__).resolve().parent
data = pd.read_csv(root / '1. rm_anova_bulk.csv')
weeks = [f'week {i}' for i in range(1,5)]
alpha = .05
results = []
checks = []
for variable in ['total_abundance','total_biomass']:
    label = variable.replace('_',' ').capitalize()
    wide = data.pivot(index=['treatment','tanks'],columns='date',values=variable).sort_index()
    if (set(wide.columns)!=set(weeks) or wide.groupby(level=0).size().tolist()!=[3,3,3]
        or not np.isfinite(wide.values).all() or len(data)!=36):
        raise ValueError('Expected three treatments, three tanks each and four complete weeks.')
    x = wide[weeks].to_numpy().reshape(3,3,4)
    grand = x.mean()
    group = x.mean(axis=(1,2),keepdims=True)
    time = x.mean(axis=(0,1),keepdims=True)
    cell = x.mean(axis=1,keepdims=True)
    tank = x.mean(axis=2,keepdims=True)
    error = x-cell-tank+group
    mse = (error**2).sum()/18
    tank_ms = 4*((tank-group)**2).sum()/6
    cov = error.reshape(9,4).T @ error.reshape(9,4)
    eps = np.clip(np.trace(cov)**2/(3*np.trace(cov@cov)),1/3,1)
    for effect,ss,df,den,ms,e in [
        ('Treatment',12*((group-grand)**2).sum(),2,6,tank_ms,1),
        ('Week',9*((time-grand)**2).sum(),3,18,mse,eps),
        ('Treatment x Week',3*((cell-group-time+grand)**2).sum(),6,18,mse,eps)]:
        f = ss/df/ms
        p = stats.f.sf(f,df,den)
        corrected = stats.f.sf(f,df*e,den*e)
        checks.append([label,effect,df,den,f,p,e,corrected])
        if effect=='Week':
            week_p = corrected
        if effect=='Treatment x Week':
            interaction_p = corrected
    if week_p >= alpha or interaction_p < alpha:
        print(label, 'Review omnibus tests before running marginal contrasts.')
        continue
    rows = []
    for i,j in combinations(range(4),2):
        change = x[:,:,j]-x[:,:,i]
        diff = change.mean()
        se = np.sqrt(change.var(axis=1,ddof=1).mean()/9)
        t = diff/se
        raw = 2*stats.t.sf(abs(t),6)
        rows.append([label,j+1,i+1,x[:,:,j].mean(),x[:,:,i].mean(),diff,se,t,6,raw])
    order = np.argsort([r[-1] for r in rows])
    adjusted = 0.
    for rank,k in enumerate(order):
        adjusted = min(1.,max(adjusted,(6-rank)*rows[k][-1]))
        rows[k].extend([adjusted,adjusted<alpha])
    results.extend(rows)

def save(rows,columns,filename):
    table = pd.DataFrame(rows,columns=columns)
    print(table.to_string(index=False))
    for col in table.select_dtypes(include='float'):
        table[col] = table[col].map(lambda v: '<0.001' if col.startswith('p_') and v<.001 else f'{v:.3f}')
    table.to_csv(root/filename,index=False,encoding='utf-8-sig')

save(checks,['Response','Effect','df1','df2','F','p_uncorrected','GG multiplier','p_used'],'MeZP_ANOVA_check.csv')
save(results,['Response','Later week','Earlier week','Later mean','Earlier mean','Change (later minus earlier)','SE','t','df','p_raw','p_Holm','Significant'],'MeZP_week_posthoc.csv')
