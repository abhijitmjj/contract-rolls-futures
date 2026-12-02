"""Post hoc decomposition of active-quote error reduction over roll and unchanged windows."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def analyze(folder):
    data=pd.read_csv(folder/'dated.csv.gz')
    coefs=json.loads((folder/'coefficients.json').read_text())
    qdata=data[data.target=='active_quote'].copy()
    qdata['nojump']=np.nan
    for setting in coefs:
        if setting['target']!='active_quote': continue
        rows=qdata.horizon==setting['horizon']
        g=qdata.loc[rows]
        beta=np.asarray(setting['beta'])
        components=[]
        for key in ('carry','forward','jump'):
            v=np.clip(g[key]/g.scale,-8,8).to_numpy()
            components.extend([np.maximum(v,0),np.minimum(v,0)])
        X=np.column_stack(components)
        reconstructed=g.simple_selected + setting['weight']*g.scale*(X@beta)
        assert np.allclose(reconstructed,g.curve,rtol=1e-10,atol=1e-10)
        qdata.loc[rows,'nojump']=g.simple_selected+setting['weight']*g.scale*(X[:,:4]@beta[:4])
    records=[]
    for (a,y,q),g in qdata.groupby(['asset','year','horizon']):
        eb=(g.simple_selected-g.actual).pow(2)
        total=eb.sum()
        one=dict(asset=a,year=y,horizon=q,dates=len(g),switch_dates=int(g.switched.sum()),simple_mse=eb.mean())
        for model in ['curve','nojump']:
            em=(g[model]-g.actual).pow(2)
            one[model+'_mse']=em.mean()
            for name,used in [('switch',g.switched),('unchanged',~g.switched)]:
                one[model+'_'+name+'_reduction_pct']=100*(eb-em)[used].sum()/total
        records.append(one)
    cells=pd.DataFrame(records)
    cells.to_csv(folder/'roll_attribution.csv',index=False)
    out={}
    for model in ['curve','nojump']:
        group=[k for k in cells if k.startswith(model+'_') and k.endswith('_pct')]
        gains=cells[group].mean().to_dict()
        gains.update({'aggregate_geometric_rmse_gain_pct':float(-100*np.expm1(.5*np.log(cells[model+'_mse']/cells.simple_mse).mean()))})
        out[model]=gains
    out['switch_dates']=int(cells.switch_dates.sum())
    out['total_dates']=int(cells.dates.sum())
    print(json.dumps(out,indent=2));(folder/'roll_attribution.json').write_text(json.dumps(out,indent=2)+'\n')


def common_support(folder):
    import tempfile
    from curve_score import run
    df=pd.read_csv(folder/'dated.csv.gz')
    keys=['asset','year','date','target_date','horizon']
    eligibility=df.groupby(keys).target.nunique().rename('n_targets').reset_index()
    shared=eligibility.loc[eligibility.n_targets==2,keys]
    paired=df.merge(shared,on=keys,how='inner',validate='many_to_one')
    assert len(paired)==2*len(shared)
    fixed=paired[paired.target=='fixed_contract']
    active=paired[paired.target=='active_quote']
    same=fixed.merge(active,on=keys,validate='one_to_one',suffixes=('_fixed','_active'))
    assert np.allclose(same.loc[~same.switched_fixed,'actual_fixed'],same.loc[~same.switched_fixed,'actual_active'],rtol=0,atol=1e-10)
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp)
        paired.to_csv(temp/'paired.csv.gz',index=False)
        run(temp/'paired.csv.gz',temp,4999)
        scores=pd.read_csv(temp/'aggregate.csv').query("model=='curve' and comparator in ['persistence','simple_selected']")
        scores.to_csv(folder/'common_support_scores.csv',index=False)


def verify_training_roll_jump(folder, data):
    from curve_features import create
    df=pd.read_csv(folder/'dated.csv.gz',parse_dates=['date','target_date'])
    test=df[df.target=='active_quote']
    manifest=json.loads((data/'manifest.json').read_text())
    checks=[]
    for m in manifest['instruments']:
        subset=test.loc[test.asset==m['asset']]
        if not len(subset): continue
        raw,_=create(data/m['file'],m['asset'])
        for q,g in raw.groupby('horizon'):
            train=g[(g.date<'2020-01-01') & (g.target_date<'2020-01-01')]
            assert len(train)==(g.split=='train').sum()
            testrows=g[g.split=='test'].merge(subset[['date','target_date','horizon','jump']],on=['date','target_date','horizon'],validate='one_to_one')
            assert train.target_date.max()<testrows.date.min()
            p0=train.switched.sum()/len(train)
            bybin=train.groupby('roll_bin').switched.agg(['sum','count'])
            rates=(bybin['sum']+10*p0)/(bybin['count']+10)
            expected=testrows.forward_jump*testrows.roll_bin.map(rates).fillna(p0)
            error=float(np.max(np.abs(expected-testrows.jump)))
            if not np.allclose(expected,testrows.jump,rtol=1e-12,atol=1e-12): raise ValueError('Error in training-only roll probability')
            checks.append(dict(asset=m['asset'],horizon=q,training_rows=len(train),latest_training_outcome=str(train.target_date.max().date()),
                earliest_test_origin=str(testrows.date.min().date()),test_rows=len(testrows),max_native_absolute_error=error))
    pd.DataFrame(checks).to_csv(folder/'roll_probability_audit.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=Path(__file__).parent/'results')
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    args=p.parse_args();analyze(args.results);common_support(args.results);verify_training_roll_jump(args.results,args.data)
