"""Score price-curve models, using paired synchronous circular blocks across markets."""
from pathlib import Path
import argparse
import itertools
import numpy as np
import pandas as pd
from curve_features import YEARS


def dates_and_losses(g,models):
    index=['asset','horizon']
    raw=g.copy()
    for k in models: raw[k]=(raw.actual-raw[k])**2
    # The panel shares a calendar grid; padded zeros add no losses for a closed
    # market. The denominator of each paired MSE ratio cancels on common support.
    frame=raw.pivot(index='date',columns=index,values=models).sort_index(axis=0).sort_index(axis=1,level=[1,2,0])
    keys=sorted(set(zip(frame.columns.get_level_values(1),frame.columns.get_level_values(2))))
    order=pd.MultiIndex.from_tuples([(m,a,q) for a,q in keys for m in models])
    arr=frame.reindex(columns=order).to_numpy()
    return len(keys), np.nan_to_num(arr,nan=0.0),keys


def bootstrap_weights(n, length, replicates, rng):
    blocks, remain=divmod(n,length)
    weights=np.zeros((replicates,n),dtype=np.float64)
    for span,draws in [(length,blocks),(remain,1 if remain else 0)]:
        if not draws: continue
        starts=rng.integers(0,n,size=(replicates,draws))
        for j in range(span):
            np.add.at(weights,(np.arange(replicates)[:,None],(starts+j)%n),1)
    return weights


def run(path,out,draws):
    df=pd.read_csv(path,parse_dates=['date','target_date'])
    models=['curve','persistence','drift','ar','simple_selected','physical_carry']
    repeated=['asset','date','target','horizon']
    if df.duplicated(repeated).any() or not np.isfinite(df[models+['actual']]).all().all():
        raise ValueError('Invalid dated forecasts')
    records=[];conditional=[];cell_tables=[]
    for target, dx in df.groupby('target'):
        losses=dx.copy()
        for k in models: losses[k]=(dx.actual-dx[k])**2
        cells=losses.groupby(['asset','year','horizon'])[models].mean().reset_index()
        cells.insert(0,'target',target)
        cell_tables.append(cells)
        # Primary gain positive when curve has smaller risk than the comparator.
        for name,group in [('all',dx),('unchanged',dx[~dx.switched]),('switched',dx[dx.switched])]:
            for (a,y,q), part in group.groupby(['asset','year','horizon']):
                c=dict(target=target,scope=name,asset=a,year=y,horizon=q,n=len(part))
                for k in ['curve','simple_selected','persistence','physical_carry']:
                    c[k+'_mse']=np.mean((part.actual-part[k])**2)
                conditional.append(c)
        sides=['persistence','simple_selected','drift','ar','physical_carry']
        for length in (22,44):
            rng=np.random.default_rng(11691+length)
            orig=[];resampled=[]
            for year in YEARS:
                ny,arr,keys=dates_and_losses(dx[dx.year==year],models)
                m=arr.sum(axis=0).reshape(ny,len(models))
                orig.append(m)
                weights=bootstrap_weights(len(arr),length,draws,rng)
                resampled.append((weights@arr).reshape(draws,ny,len(models)))
            orig=np.concatenate(orig);resampled=np.concatenate(resampled,axis=1)
            valid=(resampled[:,:,0]>0).all(axis=1) & (resampled[:,:,1]>0).all(axis=1)
            if valid.mean()<.95: raise ValueError('Insufficient bootstrap support')
            for pred,side in [('curve',s) for s in sides]+[('physical_carry','persistence')]:
                i,j=models.index(pred),models.index(side)
                dirs=.5*np.log(orig[:,i]/orig[:,j])
                gain=-100*np.expm1(dirs.mean())
                boot=-100*np.expm1(.5*np.log(resampled[valid,:,i]/resampled[valid,:,j]).mean(axis=1))
                lo,hi=np.quantile(boot,[.025,.975])
                per_market=(.5*np.log(cells[pred]/cells[side])).groupby(cells.asset).mean()
                per_year=(.5*np.log(cells[pred]/cells[side])).groupby(cells.year).mean()
                records.append(dict(target=target,model=pred,comparator=side,block=length,
                    observations=len(dx),cells=len(cells),markets=dx.asset.nunique(),draws=draws,valid_draws=valid.sum(),
                    gain_pct=gain,ci_low_pct=lo,ci_high_pct=hi,cell_wins=(dirs<0).sum(),
                    market_wins=(per_market<0).sum(),year_wins=(per_year<0).sum()))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out/'aggregate.csv',index=False)
    pd.concat(cell_tables).to_csv(out/'cell_mse.csv',index=False)
    pd.DataFrame(conditional).to_csv(out/'roll_scopes.csv',index=False)
    print(pd.DataFrame(records).query('block==22 and comparator in ["simple_selected","persistence"]').round(3).to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--forecasts',type=Path,default=Path(__file__).parent/'results'/'dated.csv.gz')
    ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    ap.add_argument('--draws',default=4999,type=int)
    args=ap.parse_args();run(args.forecasts,args.out,args.draws)
