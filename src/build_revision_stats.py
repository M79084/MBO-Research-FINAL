from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1]
raw=pd.read_csv(ROOT/'results/full_experiments/full/raw_runs.csv')
out=ROOT/'results/reviewer_revision'; out.mkdir(exist_ok=True)
rng=np.random.default_rng(20261203)
B=4000
summ=[]; eff=[]
for (fn,alg),g in raw.groupby(['function','algorithm']):
    x=g.sort_values('seed').best_fitness.to_numpy(float); n=len(x)
    boot=x[rng.integers(0,n,size=(B,n))].mean(axis=1)
    summ.append({'function':fn,'algorithm':alg,'n':n,'mean':x.mean(),'std':x.std(ddof=1),'median':np.median(x),'best':x.min(),'worst':x.max(),'mean_CI95_low':np.quantile(boot,.025),'mean_CI95_high':np.quantile(boot,.975)})
sm=pd.DataFrame(summ).sort_values(['function','algorithm'])
sm.to_csv(out/'full_23_function_descriptive_statistics_CI.csv',index=False)
for fn,gf in raw.groupby('function'):
    pivot=gf.pivot(index='seed',columns='algorithm',values='best_fitness').sort_index()
    ah=pivot['AH-MBO'].to_numpy(float)
    for alg in pivot.columns:
        if alg=='AH-MBO': continue
        comp=pivot[alg].to_numpy(float)
        d=comp-ah # positive = AH better
        nz=d[d!=0]
        if len(nz):
            ranks=pd.Series(np.abs(nz)).rank(method='average').to_numpy()
            rb=(ranks[nz>0].sum()-ranks[nz<0].sum())/ranks.sum()
            try: p=wilcoxon(comp,ah,alternative='two-sided',zero_method='wilcox',method='auto').pvalue
            except Exception: p=1.0
            boot_rb=[]
            n=len(d)
            for _ in range(B):
                db=d[rng.integers(0,n,size=n)]; dn=db[db!=0]
                if not len(dn): boot_rb.append(0.); continue
                rr=pd.Series(np.abs(dn)).rank(method='average').to_numpy()
                boot_rb.append((rr[dn>0].sum()-rr[dn<0].sum())/rr.sum())
            lo,hi=np.quantile(boot_rb,[.025,.975])
        else: rb=0.;p=1.;lo=hi=0.
        eff.append({'function':fn,'comparison':'AH-MBO vs '+alg,'n_paired':len(d),'AH_better_runs':int((d>0).sum()),'competitor_better_runs':int((d<0).sum()),'ties':int((d==0).sum()),'paired_rank_biserial_r':rb,'effect_CI95_low':lo,'effect_CI95_high':hi,'wilcoxon_p':p})
ef=pd.DataFrame(eff)
# Holm correction within each function across five comparisons
for fn,ix in ef.groupby('function').groups.items():
    p=ef.loc[ix,'wilcoxon_p'].to_numpy(); order=np.argsort(p); adj=np.empty(len(p)); run=0
    for rank,j in enumerate(order): run=max(run,min(1.,(len(p)-rank)*p[j])); adj[j]=run
    ef.loc[ix,'holm_p_within_function']=adj
    ef.loc[ix,'significant_holm_0_05']=adj<.05
ef.to_csv(out/'AH_MBO_effect_sizes_by_function.csv',index=False)
# regenerate summaries for supplementary experiments
for stem,group in [('ablation','variant'),('sensitivity','setting')]:
    df=pd.read_csv(out/f'{stem}_raw.csv')
    sm2=df.groupby(['function',group]).best_fitness.agg(n='count',mean='mean',std='std',median='median',best='min',worst='max').reset_index()
    sm2.to_csv(out/f'{stem}_summary.csv',index=False)
df=pd.read_csv(out/'diversity_raw.csv')
dsm=df.groupby(['function','algorithm','FE']).agg(n=('normalized_diversity','count'),mean_diversity=('normalized_diversity','mean'),sd_diversity=('normalized_diversity','std'),mean_relative_reduction=('relative_reduction','mean'),sd_relative_reduction=('relative_reduction','std')).reset_index()
dsm.to_csv(out/'diversity_summary.csv',index=False)
print('baseline',raw.shape,'summary',sm.shape,'effect',ef.shape)
print('\nOverall average algorithm rank on 23 function means:')
means=raw.groupby(['function','algorithm']).best_fitness.mean().unstack()
ranks=means.rank(axis=1,ascending=True)
print(ranks.mean().sort_values().to_string())
print('\nAblation means across 5 functions:')
print(pd.read_csv(out/'ablation_summary.csv').groupby('variant').mean(numeric_only=True)[['mean','std']].to_string())
print('\nSensitivity means across 5 functions:')
print(pd.read_csv(out/'sensitivity_summary.csv').groupby('setting').mean(numeric_only=True)[['mean','std']].to_string())
print('\nDiversity reduction at FE=10000:')
print(dsm[dsm.FE==10000].groupby('algorithm').mean_relative_reduction.mean().to_string())
