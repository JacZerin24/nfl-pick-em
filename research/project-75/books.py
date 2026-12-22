"""Outcome-blind Track H quality controls. No policies evaluated."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
d=Path(sys.argv[1])/'market_archive/2026/snapshots'
b=pd.concat([pd.read_csv(f) for f in sorted(d.glob('*/bookmakers.csv'))],ignore_index=True)
c=pd.concat([pd.read_csv(f) for f in sorted(d.glob('*/consensus.csv'))],ignore_index=True)
keys=['snapshot_utc','api_event_id']
assert not b.duplicated(keys+['bookmaker_key']).any() and not c.duplicated(keys).any()
def implied(x):
    return np.where(x<0,-x/(100-x),np.where(x>0,100/(100+x),np.nan))
h,a=implied(b.h2h_home_price),implied(b.h2h_away_price)
b['p']=h/(h+a)
assert np.allclose(b.p,b.h2h_home_no_vig_prob,equal_nan=True)
r=b.groupby(keys).p.median().rename('rebuilt').reset_index()
v=c.merge(r,on=keys,validate='1:1')
assert len(c)==len(r)==len(v) and np.allclose(v.rebuilt,v.consensus_home_median,equal_nan=True)
print('files,book rows,consensus rows',b.snapshot_utc.nunique(),len(b),len(c))
print('book rows missing probability, negative age, missing age, age >300s',b.p.isna().sum(),(b.book_age_seconds<0).sum(),b.book_age_seconds.isna().sum(),(b.book_age_seconds>300).sum())
print('consensus with nonpositive lead, positive lead',(c.lead_minutes<=0).sum(),(c.lead_minutes>0).sum())
x=b[(b.lead_minutes>0)&b.p.notna()].copy()
print('positive lead paired quotes',len(x))
print(x.groupby('bookmaker_key').book_age_seconds.agg(['size','median','max']).round(1).to_string())
dups=keys+['h2h_home_price','h2h_away_price','bookmaker_last_update']
print('duplicate same prices and update beyond first',x.dropna(subset=['bookmaker_last_update']).duplicated(dups).sum())
pair=x[x.bookmaker_key.isin(['lowvig','betonlineag'])].dropna(subset=['bookmaker_last_update'])
print('lowvig/betonlineag same prices and time, both present',pair.duplicated(dups).sum(),pair.duplicated(keys).sum())
print('all medians and individual two-way probabilities reproduced')
