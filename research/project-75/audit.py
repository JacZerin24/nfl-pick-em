"""Read-only Project 75 diagnostics. Run with pinned repo root and games.csv as arguments."""
from pathlib import Path
import sys, math, hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from scipy.optimize import brentq
from scipy.special import expit
ROOT, GAMES = map(Path, sys.argv[1:3])
OUT = Path(__file__).parent
raw = GAMES.read_bytes()
assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == '8482dfdc6f8422a33c8e7ac0b5eeba8d459cf986'
s = pd.read_csv(GAMES)
assert s.game_id.is_unique
def implied(a):
    return np.where(a<0,-a/(100-a),np.where(a>0,100/(100+a),np.nan))
h,a = implied(s.home_moneyline),implied(s.away_moneyline)
s['ml'] = np.isfinite(h+a)
s['p'] = pd.Series(h/(h+a)).fillna(expit(s.spread_line/6.5)).fillna(.5)
s['win'] = (s.p>=.5)==(s.home_score>s.away_score)
s['f'] = np.maximum(s.p,1-s.p)
s['tie'] = s.home_score==s.away_score
s['even'] = s.p==.5
s['spread_win'] = (s.spread_line.fillna(0)>=0)==(s.home_score>s.away_score)
s['brier'] = (s.f-s.win.astype(float))**2
s['loss'] = -np.log(np.where(s.win,s.f,1-s.f))
hist=s.loc[s.season.between(2009,2025)&s.home_score.notna()&s.away_score.notna()]
def summarize(v):
    x=v[~v.tie]
    n=len(x)
    w=int(x.win.sum())
    ci=binomtest(w,n).proportion_ci(method='wilson')
    dist=np.array([1.])
    for f in x.f:
        dist=np.convolve(dist,[1-f,f])
    k=math.ceil(.75*n)
    return dict(n=n,ties=int(v.tie.sum()),fallback=int((~x.ml).sum()),even=int(x.even.sum()),
                correct=w,accuracy=w/n,lo=ci.low,hi=ci.high,mean_fav=x.f.mean(),
                spread_correct=int(x.spread_win.sum()),brier=x.brier.mean(),logloss=x.loss.mean(),
                need=k-w,prob75_independent=dist[k:].sum())
def output(rows):
    print(pd.DataFrame.from_dict(rows,orient='index').to_csv(float_format='%.7g').strip())
reg=hist[hist.game_type=='REG']
output({y:summarize(x) for y,x in reg.groupby('season')})
for start in [2009,2016,2019]:
    x=hist[hist.season>=start]
    output({f'{start}+ {label}':summarize(z) for label,z in [
        ('REG',x[x.game_type=='REG']),('POST',x[x.game_type!='REG']),('ALL',x)]})
x=reg[(reg.season>=2019)&~reg.tie]
assert len(x)==1865 and x.win.sum()==1238
output({str(b):summarize(g) for b,g in x.groupby(pd.cut(x.f,[.5,.525,.55,.6,.65,.7,.75,.8,.9,1.01],right=False),observed=True)})
print('equal prices (n,home wins)',x.even.sum(),x.loc[x.even,'win'].sum())
for f in [.525,.55,.6,.65,.7,.8,1.01]:
    z=x[x.f<f]
    print('below',f,len(z),'misses',(~z.win).sum(),'max corrected',round((x.win.sum()+(~z.win).sum())/len(x),5))
print('season resample, fixed seed, accuracy and realized minus mean favorite')
v=x.groupby('season')[['win','f']].sum()
rng=np.random.default_rng(75)
draw=rng.integers(0,len(v),(50000,len(v)))
rates=v.to_numpy()[draw].sum(1)/x.groupby('season').size().to_numpy()[draw].sum(1)[:,None]
print(np.quantile(np.c_[rates[:,0],rates[:,0]-rates[:,1]],[.025,.975],axis=0))
for n in [272,285]:
    k=math.ceil(.75*n)
    for p in [1238/1865,1254/1865,.7,.72,.74,.75,.77,.78,.8]:
        q=binom.sf(k-1,n,p)
        print('iid n,p,one,three,five',n,*['%.6g'%z for z in (p,q,q**3,q**5)])
    print('p for 80,90,95% annual',n,[round(brentq(lambda p:binom.sf(k-1,n,p)-t,.5,.99),6) for t in [.8,.9,.95]])
for d in [4,10,20,24,30,40,60,80,100,120]:
    print('need +24',d,math.ceil((d+24)/2) if d>=24 else 'impossible')
for w,n in [(3,4),(36,58),(19,30),(5,8),(5,6)]:
    print('paired iid diagnostic',w,n,round(binomtest(w,n).pvalue,6))
print('approx disagreements for power .8, alpha .05/3 one-sided')
from scipy.stats import norm
for p in [.55,.6,.65,.7]:
    print(p,math.ceil(((norm.ppf(1-.05/3)*.5+norm.ppf(.8)*math.sqrt(p*(1-p)))/(p-.5))**2))

def read_panel(paths):
    frames=[]
    for f in sorted(paths):
        g=pd.read_csv(f)
        g['path']=f.relative_to(ROOT).as_posix()
        frames.append(g)
    v=pd.concat(frames,ignore_index=True)
    for c in ['snapshot_utc','kickoff_utc']:
        v[c]=pd.to_datetime(v[c],utc=True,format='mixed')
    print('files,rows,nonpositive lead',len(frames),len(v),(v.snapshot_utc>=v.kickoff_utc).sum())
    return v
r=ROOT/'live_archive/2026'
v=read_panel(r.glob('week_*/snapshots/*/picks.csv'))
v=v[v.snapshot_utc<v.kickoff_utc].copy()
v['official']=v.snapshot_role.isin(['FINAL_ENTRY','FALLBACK_ENTRY'])
chosen=v.sort_values(['official','snapshot_utc']).drop_duplicates('game_id',keep='last')
board=pd.read_csv(r/'season_results.csv')
done=s[(s.season==2026)&(s.game_type=='REG')&s.home_score.notna()&s.away_score.notna()]
assert set(board.game_id)==set(done.game_id)
t=chosen.merge(done[['game_id','home_score','away_score','gameday','gametime']],on='game_id',suffixes=('','_s'),validate='1:1')
t=t.merge(board[['game_id','archive_path','final_pick','market_pick','pick_correct','market_correct']],on='game_id',suffixes=('','_b'),validate='1:1')
assert len(t)==len(board) and (t.path==t.archive_path).all()
assert (t.final_pick==t.final_pick_b).all() and (t.market_pick==t.market_pick_b).all()
ko=pd.to_datetime(t.gameday_s+' '+t.gametime_s).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
print('kickoff mismatches',int((t.kickoff_utc!=ko).sum()))
timing=json.loads((OUT/'timing.json').read_text())
print('commit counts',pd.Series([len(v) for v in timing.values()]).value_counts().to_dict())
t['commit']=pd.to_datetime(t.path.map(lambda p:timing[p][0][1]),utc=True)
t['lead']=(ko-t.snapshot_utc).dt.total_seconds()/60
t['commit_lead']=(ko-t['commit']).dt.total_seconds()/60
print(t.groupby('snapshot_role')[['lead','commit_lead']].agg(['min','median','max','size']).round(2).to_string())
print('nonpositive commit lead',int((t.commit_lead<=0).sum()))
sha=hashlib.sha256((ROOT/'frozen_artifacts/prospective-v1-frozen-2025/manifest.json').read_bytes()).hexdigest()
assert (t.artifact_manifest_sha256==sha).all() and (t.training_end_season==2025).all()
p=t.p_home_market
m=p>=.5
fav=np.maximum(p,1-p)
flip=(fav>=.525)&(fav<.80)&(t.p_dog_matchup_logistic>=.5)&(t.p_dog_variance_catboost>=.5)
pick=np.where(fav<.525,t.p_home_residual>=.5,m^flip)
assert (t.final_pick==np.where(pick,t.home_team,t.away_team)).all()
assert (t.market_pick==np.where(m,t.home_team,t.away_team)).all()
tie=t.home_score==t.away_score
for name,side in [('pick',pick),('market',m)]:
    correct=(side==(t.home_score>t.away_score))&~tie
    assert (correct==t[name+'_correct'].fillna(0).astype(bool)).all()
    print(name,'correct,decisions,ties',correct.sum(),(~tie).sum(),tie.sum())
assert t.game_id.is_unique
assert (t.home_team!=t.away_team).all()
assert (t['commit']<ko).all() and (t['commit']<t.kickoff_utc).all()
assert (t.snapshot_utc<ko).all()
assert np.allclose(p,implied(t.home_moneyline)/(implied(t.home_moneyline)+implied(t.away_moneyline)))
print('changes,correct',((pick!=m)&~tie).sum(),t.loc[(pick!=m)&~tie,'pick_correct'].sum())
print('live observations per completed game')
obs=v[v.game_id.isin(t.game_id)].groupby('game_id')
print(obs.size().value_counts().sort_index().to_dict(),'changed probabilities',(obs.p_home_market.nunique()>1).sum(),'changed favorites',(obs.market_pick.nunique()>1).sum())
# Availability only. Never join a new prediction or its direction with outcomes.
h=read_panel((ROOT/'market_archive/2026/snapshots').glob('*/consensus.csv'))
print('synthetic ids',h.game_id.str.startswith('odds_').sum(),'roles',h.groupby('snapshot_role').path.nunique().to_dict())
print('same event varying ids',(h.groupby('api_event_id').game_id.nunique()>1).sum())
key=t[['game_id','away_team','home_team','snapshot_utc']].copy()
key['scheduled']=ko
q=h.rename(columns={'game_id':'source_id','snapshot_utc':'obs'}).merge(key,on=['home_team','away_team'])
q=q[(q.kickoff_utc-q.scheduled).abs()<=pd.Timedelta(hours=6)].copy()
q['lead']=(q.scheduled-q.obs).dt.total_seconds()/60
print('mapped observations, nonpositive vs schedule, changed IDs',len(q),(q.lead<=0).sum(),(q.source_id!=q.game_id).sum())
q=q[(q.lead>0)&(q.obs<q.kickoff_utc)&q.consensus_home_median.notna()].sort_values('obs')
print('matched candidate games, ambiguous events',q.game_id.nunique(),(q.groupby('game_id').api_event_id.nunique()>1).sum())
for name,u in [('72h',q[q.lead>=4320]),('24h',q[q.lead>=1440]),('pregame',q),('by pick time',q[q.obs<=q.snapshot_utc]),('raw ID pregame',q[q.source_id==q.game_id])]:
    last=u.drop_duplicates('game_id',keep='last')
    print(name,'n,median_lead_min,within_30m,median_books,has_reference,any_stale,missing_prod',
          len(last),round(last.lead.median(),2),(last.lead<=30).sum(),last.h2h_book_count.median(),last.pinnacle_home_prob.count(),(last.stale_book_count_5m>0).sum(),last.production_p_home_market.isna().sum())
print('latest after official or fallback pick',(q.drop_duplicates('game_id',keep='last').eval('obs > snapshot_utc')).sum())
print('changed kickoff')
print(t.loc[t.kickoff_utc!=ko,['game_id','kickoff_utc']].assign(updated=ko).to_string(index=False))
print('within 15/30/90 of schedule, repeats official',[(t.lead<=n).sum().item() for n in [15,30,90]],(v[v.official].groupby('game_id').size()>1).sum())
print('annual including postseason')
output({y:summarize(z) for y,z in hist.groupby('season')})
folder=ROOT/'frozen_artifacts/prospective-v1-frozen-2025'
manifest=json.loads((folder/'manifest.json').read_text())
for path,digest in manifest['files'].items():
    assert hashlib.sha256((folder/path).read_bytes()).hexdigest()==digest
print('verified manifest files',len(manifest['files']))
print('scoreboard lead counts by role vs later schedule')
print(pd.crosstab(t.snapshot_role,pd.cut(t.lead,[0,15,30,90,1440,10000])).to_string())
print('deadlines vs revised schedule: min commit lead either clock',min(t.commit_lead.min(),((t.kickoff_utc-t['commit']).dt.total_seconds()/60).min()))
print('seasonal sensitivity (beta-binomial fixed marginal, rho=0.005)')
from scipy.stats import betabinom
for rate in [1238/1865,.70,.75,.78]:
    print(rate,betabinom.sf(203,272,rate*199,(1-rate)*199))
