import pandas as pd, numpy as np, glob, factors, load
def build():
    p=pd.read_parquet('preds_NBA.parquet').sort_values('date').reset_index(drop=True).drop_duplicates('game_id')
    allg=load.load('NBA')[['date','home','away','game_id']].drop_duplicates('game_id')
    long=pd.concat([allg[['date','home','game_id']].rename(columns={'home':'team'}),allg[['date','away','game_id']].rename(columns={'away':'team'})]).sort_values('date')
    long['rest']=long.groupby('team').date.diff().dt.days
    long=long.drop_duplicates(['game_id','team'])
    p=p.merge(long[['game_id','team','rest']].rename(columns={'team':'home','rest':'h_rest'}),on=['game_id','home'],how='left')
    p=p.merge(long[['game_id','team','rest']].rename(columns={'team':'away','rest':'a_rest'}),on=['game_id','away'],how='left')
    p['h_b2b']=(p.h_rest==1).astype(int); p['a_b2b']=(p.a_rest==1).astype(int); p['rest_diff']=(p.h_rest-p.a_rest).clip(-3,3)
    tb=pd.concat([pd.read_parquet(f,columns=['game_id','team_id','game_date','field_goals_attempted','offensive_rebounds','total_turnovers','free_throws_attempted']) for f in sorted(glob.glob('data/nba_tbox_*.parquet'))])
    for c in ['field_goals_attempted','offensive_rebounds','total_turnovers','free_throws_attempted']: tb[c]=pd.to_numeric(tb[c],errors='coerce')
    tb['poss']=tb.field_goals_attempted-tb.offensive_rebounds+tb.total_turnovers+0.44*tb.free_throws_attempted
    tb['date']=pd.to_datetime(tb.game_date); tb=tb.sort_values('date'); tb['team_id']=tb.team_id.astype(str); tb['game_id']=tb.game_id.astype(str)
    tb=tb.drop_duplicates(['game_id','team_id'])
    tb['pace_prior']=tb.groupby('team_id').poss.transform(lambda s: s.shift(1).ewm(halflife=10,min_periods=5).mean())
    pc=tb[['game_id','team_id','pace_prior']]
    p=p.merge(pc.rename(columns={'team_id':'home','pace_prior':'h_pace'}),on=['game_id','home'],how='left').merge(pc.rename(columns={'team_id':'away','pace_prior':'a_pace'}),on=['game_id','away'],how='left')
    p['pace_sum']=p.h_pace+p.a_pace
    off=pd.concat([pd.read_parquet(f,columns=['game_id','official_display_name']) for f in sorted(glob.glob('data/nba_off_*.parquet'))]); off['game_id']=off.game_id.astype(str)
    d=p.dropna(subset=['hs','mkt_margin']).copy(); d['act_m']=d.hs-d.as_; d['act_t']=d.hs+d.as_
    d['r_m']=d.act_m-d.mkt_margin; d['r_t']=d.act_t-d.mkt_total
    o=off.merge(d[['game_id','date','r_m','r_t']],on='game_id').sort_values('date').reset_index(drop=True)
    o['ref_t']=factors.walk_mean(o,'official_display_name','r_t',80); o['ref_m']=factors.walk_mean(o,'official_display_name','r_m',80)
    crew=o.groupby('game_id')[['ref_t','ref_m']].mean()
    d=d.merge(crew,left_on='game_id',right_index=True,how='left')
    d['model_edge']=d.p_margin-d.mkt_margin; d['model_tedge']=d.p_total-d.mkt_total
    d['pace_dev']=d.pace_sum-d.pace_sum.rolling(500,min_periods=50).mean()
    return d
if __name__=='__main__':
    d=build(); test=d.season>=2023
    F_m=['model_edge','rest_diff','h_b2b','a_b2b','ref_m']; F_t=['model_tedge','pace_dev','h_b2b','a_b2b','ref_t']
    print('ref coverage',round(d.ref_t.notna().mean(),3),'pace cov',round(d.pace_dev.notna().mean(),3))
    print(factors.univariate(d,F_m,'r_m',test).pivot(index='factor',columns='part',values='corr_with_result_vs_line'))
    print(factors.univariate(d,F_t,'r_t',test).pivot(index='factor',columns='part',values='corr_with_result_vs_line'))
    for lab,f,t in [('spread',F_m,'r_m'),('total',F_t,'r_t')]:
        r,m=factors.evaluate(d.fillna({'ref_m':0,'ref_t':0}),f,t,test,lab); print(r)
    for name,mask,col,sign in [('away b2b -> home covers',(d.a_b2b==1)&(d.h_b2b==0),'r_m',1),('home b2b -> away covers',(d.h_b2b==1)&(d.a_b2b==0),'r_m',-1),('any b2b under',(d.h_b2b+d.a_b2b)>=1,'r_t',-1)]:
        for part,pm in [('train',~test),('test',test)]:
            x=d[mask&pm&(d[col]!=0)]; print(name,part,len(x),round((np.sign(x[col])==sign).mean(),4))
    d.to_parquet('nba_factor_frame.parquet')
