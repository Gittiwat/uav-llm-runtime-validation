import sys, pandas as pd, numpy as np, math
from scipy.stats import wilcoxon
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
d=pd.read_csv(sys.argv[1].rstrip('/')+'/runs_full/run_summary.csv')
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return p,c-h,c+h
rows=[]
for (s,c),g in d.groupby(['scenario','condition']):
    k=g.success.sum(); n=len(g); p,lo,hi=wilson(k,n)
    r=dict(scenario=s,condition=c,success=f"{k}/{n}",wilson=f"[{lo:.3f}, {hi:.3f}]",first_attempt=int(g.success_first_attempt.sum()))
    for m in ['makespan','total_path','spl','opt_gap_mean','time_to_recover','load_balance_cv','llm_latency_mean']:
        x=g[m].dropna()
        r[m]=f"{x.median():.2f} [{x.quantile(.25):.2f}–{x.quantile(.75):.2f}] n={len(x)}" if len(x) else "-"
    rows.append(r)
T=pd.DataFrame(rows); print(T.to_string()); T.to_csv('table_descriptive.csv',index=False)
# paired tests
res=[]
for s in ['S0','S1','S2','S3']:
    for a,b in [('Proposed','B1'),('Proposed','B2')]:
        for m in ['makespan','total_path','spl','opt_gap_mean','time_to_recover']:
            A=d[(d.scenario==s)&(d.condition==a)].set_index('seed')[m]
            B=d[(d.scenario==s)&(d.condition==b)].set_index('seed')[m]
            j=pd.concat([A,B],axis=1,keys=['a','b']).dropna()
            diff=j.a-j.b
            if len(j)<5 or (diff==0).all(): 
                res.append(dict(scenario=s,contrast=f"{a}-{b}",metric=m,n=len(j),med_diff=diff.median() if len(j) else np.nan,p=np.nan,r=np.nan)); continue
            st=wilcoxon(j.a,j.b,zero_method='wilcox',method='auto')
            nz=(diff!=0).sum()
            # rank-biserial r
            ranks=diff[diff!=0].abs().rank(); rpos=ranks[diff[diff!=0]>0].sum(); rneg=ranks[diff[diff!=0]<0].sum()
            rb=(rpos-rneg)/(rpos+rneg)
            res.append(dict(scenario=s,contrast=f"{a}-{b}",metric=m,n=len(j),med_diff=round(diff.median(),3),p=st.pvalue,r=round(rb,3)))
R=pd.DataFrame(res)
# Holm within each scenario x contrast family across metrics
R['p_holm']=np.nan
for key,g in R.dropna(subset=['p']).groupby(['scenario','contrast']):
    ps=g.p.sort_values(); m=len(ps); adj=[]; run=0
    for i,(idx,p) in enumerate(ps.items()):
        run=max(run,min(1,(m-i)*p)); R.loc[idx,'p_holm']=run
R['p']=R.p.round(4); R['p_holm']=R.p_holm.round(4)
print(R.to_string()); R.to_csv('table_wilcoxon.csv',index=False)
