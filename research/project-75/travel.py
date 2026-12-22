"""Rerun the schedule-only part of Track E without importing the PBP pipeline."""
from pathlib import Path
import sys,types,hashlib
import pandas as pd
import numpy as np
from scipy.special import expit
root,file=map(Path,sys.argv[1:3])
raw=file.read_bytes()
assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()=='8482dfdc6f8422a33c8e7ac0b5eeba8d459cf986'
# Stub unused top-level import. Only call the original travel functions from the pinned source.
sys.path.insert(0,str(root/'scripts'))
stub=types.ModuleType('phase1_backtest')
stub.build_model_table=None
sys.modules['phase1_backtest']=stub
import track_e_travel_body_clock as e
x=pd.read_csv(file).query("2009<=season<=2025 and game_type=='REG'").copy()
x.gameday=pd.to_datetime(x.gameday)
def implied(a):
    return np.where(a<0,-a/(100-a),np.where(a>0,100/(100+a),np.nan))
h,a=implied(x.home_moneyline),implied(x.away_moneyline)
x['market_home_prob']=pd.Series(h/(a+h),index=x.index).fillna(expit(x.spread_line/6.5)).fillna(.5)
x['home_win']=np.where(x.result>0,1.,np.where(x.result<0,0.,np.nan))
x=e.add_travel_features(x).dropna(subset=['home_win','kickoff_utc'])
named='2022_07_CHI_NE 2022_15_NYG_WAS 2022_16_LV_PIT 2023_14_TEN_MIA 2024_12_TB_NYG 2025_17_ARI_CIN'.split()
cols=['game_id','home_moneyline','away_moneyline','market_home_prob','home_win']
print('Listed in Track E')
print(x.loc[x.game_id.isin(named),cols].to_string(index=False))
for grid in [e.PENALTIES,(300.,1000.,3000.,10000.,30000.,100000.)]:
    e.PENALTIES=grid
    for features in [e.MAIN_FEATURES,[*e.MAIN_FEATURES,*e.INTERACTIONS]]:
        penalty,_=e.select_penalty(x,features)
        g=e.holdout_predictions(x,features,penalty,'replay')
        changed=(g.p_home_replay>=.5)!=(g.market_home_prob>=.5)
        print('grid max,features,penalty,changed,model wins on changes',max(grid),len(features),penalty,changed.sum(),((g.p_home_replay[changed]>=.5)==g.home_win[changed]).sum())
        if max(grid)>1000:
            print(g.loc[changed,cols+['p_home_replay']].to_string(index=False))
