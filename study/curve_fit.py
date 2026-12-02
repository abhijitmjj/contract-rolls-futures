"""Fit and score frozen pooled curve regressions on validation and untouched test windows."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from curve_features import create, HORIZONS, TARGETS, YEARS


def add_references(df,target):
    """One fit per instrument, horizon and outcome. All means fitted before 2020."""
    parts=[];selection=[]
    for (a,q),g in df.groupby(['asset','horizon']):
        g=g.copy(); tr=g.split.eq('train'); va=g.split.eq('validation')
        g['persistence']=0.0
        g['drift']=g['train_drift_'+target]
        X=g[['h1','h5','h22']].clip(-8,8).to_numpy()
        X=np.column_stack([np.ones(len(X)),X])
        y=(g.actual/g.scale).to_numpy()
        A=X[tr].T@X[tr]/tr.sum()+np.diag([0,.1,.1,.1])
        beta=np.linalg.solve(A,X[tr].T@y[tr]/tr.sum())
        g['ar']=g.scale*(X@beta)
        baselines=['persistence','drift','ar']
        losses=[np.mean((g.loc[va,k]-g.loc[va,'actual'])**2) for k in baselines]
        best=baselines[np.argmin(losses)]
        g['simple_selected']=g[best];g['selected_name']=best
        train_roll=g.loc[tr].groupby('roll_bin').switched.agg(['sum','size'])
        unconditional=g.loc[tr,'switched'].mean()
        prob=(train_roll['sum']+10*unconditional)/(train_roll['size']+10)
        g['jump']=g.forward_jump*g.roll_bin.map(prob).fillna(unconditional)
        sel=dict(asset=a,horizon=q,target=target,selected_name=best)
        sel.update({k:float(v) for k,v in zip(baselines,losses)})
        selection.append(sel);parts.append(g)
    return pd.concat(parts,ignore_index=True),selection


def ridge(grid,y,weights,penalty):
    A=(grid.T*weights)@grid+penalty*np.eye(grid.shape[1])
    return np.linalg.solve(A,grid.T@(weights*y))


def curve_model(g,target,signal_names=None):
    g=g.copy().reset_index(drop=True)
    tr=g.split.eq('train');va=g.split.eq('validation')
    signals=[]
    if signal_names is None:
        signal_names = ['carry', 'forward'] + (['jump'] if target=='active_quote' else [])
    for key in signal_names:
        v=(g[key]/g.scale).clip(-8,8).to_numpy()
        signals.extend([np.maximum(v,0),np.minimum(v,0)])
    X=np.column_stack(signals)
    y=((g.actual-g.simple_selected)/g.scale).to_numpy()
    counts=g.loc[tr].groupby('asset').asset.transform('size').to_numpy()
    w=1/counts/g.loc[tr,'asset'].nunique()
    models=[];options=[]
    refs=g.loc[va].assign(b=lambda d:(d.actual-d.simple_selected)**2).groupby('asset').b.mean()
    for penalty in (1.0,.1,.01):
        beta=ridge(X[tr],y[tr],w,penalty)
        pred=(X@beta)*g.scale.to_numpy()
        for shrink in (0.,.25,.5,1.):
            f=g.simple_selected.to_numpy()+shrink*pred
            scores=g.loc[va,['asset','actual']].assign(error=(g.loc[va,'actual']-f[va])**2).groupby('asset').error.mean()
            value=np.log(scores/refs).mean()/2
            models.append((float(value),shrink,-penalty,beta,f))
            options.append(dict(target=target,horizon=int(g.horizon.iloc[0]),penalty=penalty,weight=shrink,validation_log_ratio=float(value)))
    best=min(models,key=lambda x:x[:3])
    g['curve']=best[-1]
    g['physical_carry']=g.carry
    coeff=dict(target=target,horizon=int(g.horizon.iloc[0]),weight=best[1],penalty=-best[2],beta=best[3].tolist())
    return g,options,coeff


def run(data,out):
    manifest=json.loads((data/'manifest.json').read_text())
    frames=[];availability=[]
    for row in manifest['instruments']:
        g,avail=create(data/row['file'],row['asset'])
        frames.append(g);availability.append(avail)
    full=pd.concat(frames,ignore_index=True)
    coverage=[];eligible=[]
    for (a,q),g in full.groupby(['asset','horizon']):
        for target in TARGETS:
            for split,year in [('train',0),('validation',2020),*[('test',y) for y in YEARS]]:
                dx=g[g.split.eq(split)]
                if split=='test': dx=dx[dx.year.eq(year)]
                n=dx[target].notna().sum()
                minimum=500 if split=='train' else 80
                coverage.append(dict(asset=a,horizon=q,target=target,split=split,year=year,n=n,available_origin_targets=len(dx),
                                     n_switch_observed=dx.loc[dx[target].notna(),'switched'].sum(),
                                     n_switch_available=dx.switched.sum(),eligible=n>=minimum))
    cover=pd.DataFrame(coverage)
    assert set(cover.asset)=={e['asset'] for e in manifest['instruments']}
    eligible=cover.groupby('asset').eligible.all(); admitted=eligible.index[eligible]
    if len(admitted)<3: raise ValueError('Insufficient data')
    print('eligible',len(admitted),list(admitted),'excluded',list(eligible.index[~eligible]),flush=True)
    full=full[full.asset.isin(admitted)].copy()
    outs=[];settings=[];choices=[];validation=[]
    for target in TARGETS:
        df=full.dropna(subset=[target]).copy();df['actual']=df[target]
        df,selected=add_references(df,target);choices.extend(selected)
        for q,g in df.groupby('horizon'):
            g,options,coeff=curve_model(g,target);settings.append(coeff);validation.extend(options)
            g['target']=target
            cols='asset horizon date target_date year target start_contract end_active_contract switched actual scale carry forward forward_jump jump physical_carry persistence drift ar simple_selected selected_name curve'.split()
            outs.append(g.loc[g.split.eq('test'),cols])
    out.mkdir(exist_ok=True,parents=True)
    pd.concat(outs,ignore_index=True).to_csv(out/'dated.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    cover.to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(availability).to_csv(out/'sources.csv',index=False)
    pd.DataFrame(choices).to_csv(out/'simple_choice.csv',index=False)
    pd.DataFrame(validation).to_csv(out/'validation_grid.csv',index=False)
    (out/'coefficients.json').write_text(json.dumps(settings,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    args=ap.parse_args();run(args.data,args.out)
