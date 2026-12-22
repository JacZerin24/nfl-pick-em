"""Descriptive public forecast replication. No 2026 scoring. Input directory from command line."""
import sys, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.special import expit
def read(file,blob):
    f=Path(sys.argv[1])/file
    b=f.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==blob
    return pd.read_csv(f)
s=read('games.csv','8482dfdc6f8422a33c8e7ac0b5eeba8d459cf986')
s=s[s.season.between(2009,2025)&s.result.notna()&s.result.ne(0)].copy()
def implied(a):
    return np.where(a<0,-a/(100-a),np.where(a>0,100/(100+a),np.nan))
h,a=implied(s.home_moneyline),implied(s.away_moneyline)
s['m']=pd.Series(h/(h+a),index=s.index).fillna(expit(s.spread_line/6.5)).fillna(.5)
def report(label,z,col):
    x=z.dropna(subset=[col,'m'])
    p=x[col]
    y=x.result.gt(0).astype(int)
    c=p.ge(.5)==y
    m=x.m.ge(.5)==y
    assert p.between(0,1).all()
    print(label,len(x),c.sum(),m.sum(),(c&~m).sum(),(m&~c).sum(),
          *[round(z,5) for z in [c.mean(),m.mean(),((p-y)**2).mean(),((x.m-y)**2).mean()]])
print('sample n system market gained lost system_acc market_acc system_Brier market_Brier')
elo=read('elo.csv','ce2638fa73a379ff9c5ad43c7261e51774744ae3').query('season>=2009').copy()
for col in ['team1','team2']:
    elo[col]=elo[col].replace({'OAK':'LV','WSH':'WAS','LAR':'LA'})
elo['key']=elo.date+elo[['team1','team2']].apply(lambda r:''.join(sorted(r)),axis=1)
for col in ['home_team','away_team']:
    s[col]=s[col].replace({'OAK':'LV','STL':'LA','SD':'LAC'})
s['game_id']=s.game_id.str.replace('_LA_', '_LAR_').str.replace('_LA$', '_LAR',regex=True).str.replace('_LV','_OAK')
s['key']=s.gameday+s[['home_team','away_team']].apply(lambda r:''.join(sorted(r)),axis=1)
s0=s[s.season<=2020]
x=s0.merge(elo[['key','team1','elo_prob1','score1','score2']],on='key',validate='1:1')
assert len(x)==len(s0)
print('elo expected, matched',len(s0),len(x))
assert (np.where(x.team1==x.home_team,x.score1-x.score2,x.score2-x.score1)==x.result).all()
x['elo']=np.where(x.team1==x.home_team,x.elo_prob1,1-x.elo_prob1)
report('538-basic-2009-20-REG',x[x.game_type=='REG'],'elo')
report('538-basic-2009-20-ALL',x,'elo')
n=read('nfelo.csv','9220d3be125a6dfab520d080174c173a322b7153')
x=s[s.season>=2019].merge(n,on='game_id',validate='1:1')
assert len(x)==len(s[s.season>=2019])
for scope,z in [('REG',x[x.game_type=='REG']),('ALL',x)]:
    for col in ['nfelo_home_probability_open','nfelo_home_probability_close','home_implied_win_probability_open','home_implied_win_probability_close']:
        report(col+'-2019-25-'+scope,z,col)
    z=z.dropna(subset=['home_implied_win_probability_open','home_implied_win_probability_close'])
    op=z.home_implied_win_probability_open.ge(.5)
    cl=z.home_implied_win_probability_close.ge(.5)
    print(scope,'book side switches, close wins',sum(op!=cl),sum((op!=cl)&(cl==(z.result>0))))
for y,g in x[x.game_type=='REG'].groupby('season'):
    report('nfelo-close-'+str(y),g,'nfelo_home_probability_close')
pr=read('projections.csv','98b971ae11eacb6a95255b15cc5e2ac84705ff82').query('season<=2025')
print('duplicate rows beyond first',pr.game_id.duplicated().sum())
print('discard all repeated ids for published-series sensitivity')
u=s[s.season>=2021]
v=u.merge(pr[['game_id','home_probability_nfelo']].drop_duplicates('game_id',keep=False),on='game_id',validate='1:1')
print('possible vs matched',len(u),len(v))
report('historic-projections-2021-25-ALL',v,'home_probability_nfelo')
