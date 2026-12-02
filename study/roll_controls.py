"""Compare the active-contract forecaster against lower-complexity ex-ante roll rules."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from curve_features import create, YEARS
from curve_fit import add_references, curve_model
from curve_score import dates_and_losses, bootstrap_weights


def score(df, out, draws):
    comparisons = [('curve', s) for s in ['persistence','simple_selected','jump_unit','simple_plus_jump','jump_only','slope_only','roll_selected']]
    comparisons.extend([(s, 'simple_selected') for s in ['jump_unit','simple_plus_jump','jump_only','slope_only','roll_selected']])
    models=list(dict.fromkeys(k for pair in comparisons for k in pair))
    records=[];scopes=[]
    for scope,sub in [('all',df),('switch',df[df.switched]),('unchanged',df[~df.switched])]:
        sq=sub[['asset','year','horizon']].copy()
        for m in models: sq[m]=(sub.actual-sub[m])**2
        cells=sq.groupby(['asset','year','horizon'])[models].mean()
        for i,j in comparisons:
            valid=(cells[i]>0)&(cells[j]>0)
            d=.5*np.log(cells.loc[valid,i]/cells.loc[valid,j])
            scopes.append(dict(scope=scope,model=i,comparator=j,observations=len(sub),available_cells=len(cells),
                               positive_loss_cells=valid.sum(),equal_cell_gain_pct=-100*np.expm1(d.mean())))
    pd.DataFrame(scopes).to_csv(out/'roll_control_scopes.csv',index=False)
    for length in [22,44]:
        rng=np.random.default_rng(11691+length)
        original=[];resamples=[];all_keys=[]
        for year in YEARS:
            n,arr,keys=dates_and_losses(df[df.year==year],models)
            all_keys.extend([(a,q,year) for a,q in keys])
            original.append(arr.sum(axis=0).reshape(n,len(models)))
            weights=bootstrap_weights(len(arr),length,draws,rng)
            resamples.append((weights@arr).reshape(draws,n,len(models)))
        orig=np.concatenate(original);boot=np.concatenate(resamples,axis=1)
        for focal,ref in comparisons:
            i,j=models.index(focal),models.index(ref)
            delta=.5*np.log(orig[:,i]/orig[:,j])
            supported=(boot[:,:,i]>0).all(axis=1)&(boot[:,:,j]>0).all(axis=1)
            replicates=-100*np.expm1(.5*np.log(boot[supported,:,i]/boot[supported,:,j]).mean(axis=1))
            lo,hi=np.quantile(replicates,[.025,.975])
            wins=pd.DataFrame(all_keys,columns=['asset','horizon','year']).assign(log_rmse_ratio=delta)
            records.append(dict(model=focal,comparator=ref,block=length,draws=draws,valid_draws=supported.sum(),
                                origins=len(df),cells=len(delta),gain_pct=-100*np.expm1(delta.mean()),
                                ci_low_pct=lo,ci_high_pct=hi,
                                market_wins=(wins.groupby('asset').log_rmse_ratio.mean()<0).sum(),
                                year_wins=(wins.groupby('year').log_rmse_ratio.mean()<0).sum()))
    result=pd.DataFrame(records);result.to_csv(out/'roll_control_scores.csv',index=False)
    print(result[result.block==22].round(4).to_string(index=False))


def run(data,out,draws):
    master=pd.read_csv(out/'dated.csv.gz',parse_dates=['date','target_date'])
    master=master[master.target=='active_quote']
    admitted=set(master.asset)
    manifest=json.loads((data/'manifest.json').read_text())
    ds=[create(data/r['file'],r['asset'])[0] for r in manifest['instruments'] if r['asset'] in admitted]
    panel=pd.concat(ds,ignore_index=True).dropna(subset=['active_quote']).copy();panel['actual']=panel.active_quote
    panel,_=add_references(panel,'active_quote')
    outputs=[];parameters=[];selections=[]
    for q,g in panel.groupby('horizon'):
        g,_,_=curve_model(g,'active_quote')
        g['jump_unit']=g.jump
        g['simple_plus_jump']=g.simple_selected+g.jump
        for name,features in [('jump_only',['jump']),('slope_only',['carry','forward'])]:
            restricted,_,coeff=curve_model(g,'active_quote',features)
            g[name]=restricted.curve
            coeff['model']=name;parameters.append(coeff)
        candidates=['persistence','simple_selected','jump_unit','simple_plus_jump','jump_only']
        subgroups=[]
        for asset,sub in g.groupby('asset'):
            sub=sub.copy()
            v=sub[sub.split=='validation']
            mses={m:(v[m]-v.actual).pow(2).mean() for m in candidates}
            choice=min(candidates,key=mses.get)
            sub['roll_selected']=sub[choice]
            sub['roll_rule']=choice
            selections.append(dict(asset=asset,horizon=q,selected=choice,**mses))
            subgroups.append(sub[sub.split=='test'])
        outputs.extend(subgroups)
    tests=pd.concat(outputs,ignore_index=True)
    columns='asset year date target_date horizon actual switched curve persistence simple_selected jump_unit simple_plus_jump jump_only slope_only roll_selected roll_rule'.split()
    tests=tests[columns].copy()
    keys=['asset','year','horizon','date','target_date']
    audit=tests.merge(master[keys+['curve','actual','simple_selected']],on=keys,how='outer',validate='one_to_one',suffixes=('','_master'),indicator=True)
    assert (audit._merge=='both').all()
    for k in ('curve','actual','simple_selected'):
        assert np.allclose(audit[k],audit[k+'_master'],rtol=1e-12,atol=1e-10)
    tests.to_csv(out/'dated_roll_controls.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(selections).to_csv(out/'roll_control_selection.csv',index=False)
    (out/'roll_control_coefficients.json').write_text(json.dumps(parameters,indent=2)+'\n')
    score(tests,out,draws)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    p.add_argument('--results',type=Path,default=Path(__file__).parent/'results')
    p.add_argument('--draws',type=int,default=4999)
    args=p.parse_args();run(args.data,args.results,args.draws)
