import sys, pandas as pd, json, glob, os, math, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',50)
B=sys.argv[1].rstrip('/')+'/'   # folder that holds runs_full, runs_full_p1 and runs_full_p2
a=pd.read_csv(B+'runs_full/attempts_log.csv')
fin=a.sort_values('attempt').groupby(['scenario','seed','condition']).tail(1)
S=pd.read_csv(B+'runs_full/run_summary.csv').set_index('run_id')
out=[]; neg=[]
for rd in fin.rundir:
    p=B+rd.replace('/home/user/drone_ws/','')
    e=pd.read_csv(p+'/events.csv'); plan=json.load(open(p+'/plan.json'))
    rid=e.run_id.iloc[0]; cond=e.condition.iloc[0]; sc=e.scenario.iloc[0]
    ex=lambda s: json.loads(s) if isinstance(s,str) and s.strip() else {}
    term=e[e.event_type.isin(['COMPLETE','ABORT'])].iloc[-1]
    tx=ex(term.extra); cum=json.loads(term.per_drone_cum_distance)
    dec=e[e.event_type=='DECISION']
    reach=e[(e.event_type=='REACHED')&(e.reached==1)]
    inj=e[e.event_type=='EVENT_INJECT']; iev=ex(inj.extra.iloc[0]) if len(inj) else {}
    # decision lag: time from previous REACHED (or START+settle) to DECISION
    lags=[]
    for _,d in dec.iterrows():
        prev=e[(e.time<=d.time)&(e.event_type.isin(['REACHED','EVENT_INJECT','START']))]
        lags.append(d.time-prev.time.max())
    gaps=[(ex(x)['C_method']-ex(x)['C_opt']) for x in dec.extra if ex(x).get('C_opt')]
    for _,d in dec.iterrows():
        xx=ex(d.extra)
        if xx.get('C_opt') and xx['C_method']<xx['C_opt']-1e-6: neg.append((rid,round(d.time,1),xx))
    r=dict(run_id=rid,cond=cond,sc=sc,seed=e.seed.iloc[0],
      success=int(term.event_type=='COMPLETE'),
      makespan=term.time if term.event_type=='COMPLETE' else np.nan,
      total_path=sum(cum.values()),
      n_dec=len(dec), fallback=(dec.used_fallback.astype(str)=='True').sum(),
      visible_reject=dec.rationale.astype(str).str.startswith('safety reject').sum(),
      halluc_caught=tx.get('hallucination_caught',0), empty_fb=tx.get('empty_proposal_fallback',0),
      would_reject=tx.get('safety_would_reject',0),
      would_reject_rows=pd.to_numeric(dec.safety_would_reject,errors='coerce').fillna(0).gt(0).sum(),
      lat_sum=pd.to_numeric(dec.llm_latency,errors='coerce').sum(),
      lag_sum=sum(lags), lag_mean=np.mean(lags) if lags else np.nan,
      ev_type=iev.get('type',''), submode=iev.get('submode',iev.get('mode','')))
    # S3 checks
    if iev.get('type')=='S3_priority':
        tid=str(iev.get('target_id')); tr=reach[reach.target_id.astype(str)==tid]
        r['prio_ttr']=(tr.time.iloc[0]-inj.time.iloc[0]) if len(tr) else np.nan
        r['deadline_met']=int(len(tr)>0 and tr.time.iloc[0]-inj.time.iloc[0]<=iev.get('deadline',20.0)+1e-9)
        r['deadline']=iev.get('deadline')
    if iev.get('submode')=='range_limit':
        did=int(iev['drone_id']); lim=iev['range_limit']; t0=inj.time.iloc[0]
        asg=e[(e.event_type=='ASSIGN')&(e.time>=t0)&(e.drone_id==did)]
        r['range_viol']=int(((np.hypot(asg.assign_x-asg.target_x,asg.assign_y-asg.target_y))>lim+1e-6).sum())
    if iev.get('submode')=='nofly':
        x0,y0,x1,y1=iev.get('rect',iev.get('nofly_rect',[None]*4)) if (iev.get('rect') or iev.get('nofly_rect')) else [-2,-2,4,4]
        t0=inj.time.iloc[0]; asg=e[(e.event_type=='ASSIGN')&(e.time>=t0)]
        r['nofly_target_assigned']=int(((asg.target_x.between(x0,x1))&(asg.target_y.between(y0,y1))).sum())
        r['nofly_keys']=list(iev.keys())
    out.append(r)
R=pd.DataFrame(out); R.to_csv('recomputed.csv',index=False)
# compare with summary
print('success mismatch',(j.success!=j['success']).sum() if False else (R.set_index('run_id').success!=S.success.reindex(R.run_id).values).sum())
print('makespan maxdiff',np.nanmax(abs(R.set_index('run_id').makespan-S.makespan.reindex(R.run_id).values)))
print('path maxdiff',np.nanmax(abs(R.set_index('run_id').total_path-S.total_path.reindex(R.run_id).values)))
print('ndec mismatch',(R.set_index('run_id').n_dec!=S.n_decisions.reindex(R.run_id).values).sum())
print('neg gaps',len(neg)); [print(x) for x in neg[:8]]
print(R.groupby(['sc','cond'])[['n_dec','fallback','visible_reject','halluc_caught','empty_fb','would_reject','would_reject_rows']].sum())
print(R.groupby(['sc','cond'])[['lat_sum','lag_sum']].median())
print(R[R.sc=='S3'].groupby(['submode','cond']).agg(n=('run_id','count'),deadline_met=('deadline_met','sum'),range_viol=('range_viol','sum'),nofly=('nofly_target_assigned','sum')))
print(R[R.submode=='nofly'].nofly_keys.head(1).tolist())
