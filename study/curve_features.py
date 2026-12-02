"""Construct daily contract-identified targets and forecast-origin curve features."""
import numpy as np
import pandas as pd

ROLES = ("PRICE", "CARRY", "FORWARD")
HORIZONS = (1,5,22)
TARGETS = ("fixed_contract","active_quote")
YEARS = (2021,2022,2023)


def mark(df, contract, offset=0):
    """Find contract's mark at current row + offset in deterministic role order."""
    found = pd.Series(np.nan, index=df.index)
    for role in ROLES:
        price = df[role].shift(-offset)
        identifier = df[role + "_CONTRACT"].shift(-offset)
        found = found.fillna(price.where(contract.eq(identifier)))
    return found


def delivery_date(identifier):
    dates = identifier.astype("Int64").astype("string").str[:6]
    return pd.to_datetime(dates, format="%Y%m", errors="coerce")


def create(frame_path, asset):
    x=pd.read_csv(frame_path,parse_dates=["DATETIME"])
    for role in ROLES:
        x[role]=pd.to_numeric(x[role],errors="coerce")
        x[role+"_CONTRACT"]=pd.to_numeric(x[role+"_CONTRACT"],errors="coerce")
    x=x.sort_values("DATETIME",kind="stable")
    x=x.loc[x.PRICE.notna() & x.PRICE_CONTRACT.notna()].copy()
    x["date"]=x.DATETIME.dt.normalize()
    x=x.loc[x.date.dt.weekday<5].drop_duplicates("date",keep="last").set_index("date").sort_index()
    x=x.loc['2004-01-01':'2023-12-31'].copy()
    if not x.index.is_unique or not x.index.is_monotonic_increasing: raise ValueError(asset)
    price=x.PRICE
    prev_mark=mark(x,x.PRICE_CONTRACT.shift(1))
    r=prev_mark-price.shift(1)
    sigma=r.pow(2).rolling(60,min_periods=40).mean().pow(0.5).where(lambda v:v>1e-10)
    hist=pd.DataFrame({f'h{n}':r.rolling(n,min_periods=n).sum()/(sigma*np.sqrt(n)) for n in [1,5,22]})
    date=pd.Series(x.index,index=x.index)
    delivery=delivery_date(x.PRICE_CONTRACT)
    days=(delivery-date).dt.days
    bins=pd.cut(days,[-np.inf,0,30,60,90,180,np.inf],labels=False)
    month_p=delivery.dt.year*12+delivery.dt.month
    slopes={}
    for role in ['CARRY','FORWARD']:
        other=delivery_date(x[role+"_CONTRACT"])
        gap=other.dt.year*12+other.dt.month-month_p
        slopes[role]=(price-x[role])/gap.where(gap!=0)
    c=slopes['CARRY'].fillna(slopes['FORWARD'])
    f=slopes['FORWARD'].fillna(slopes['CARRY'])
    forward_jump=(x.FORWARD-price).where(x.FORWARD_CONTRACT.ne(x.PRICE_CONTRACT)).fillna(0)
    switches=x.PRICE_CONTRACT.ne(x.PRICE_CONTRACT.shift()).cumsum()
    train=(date.dt.year<=2019)
    drifts={'fixed_contract':float(r[train].mean()),'active_quote':float(price.diff()[train].mean())}
    out=[]
    for q in HORIZONS:
        df=hist.copy()
        df['asset']=asset;df['date']=date;df['horizon']=q
        due=date.shift(-q)
        df['target_date']=due
        df['start_contract']=x.PRICE_CONTRACT.astype('Int64')
        df['end_active_contract']=x.PRICE_CONTRACT.shift(-q).astype('Int64')
        df['scale']=sigma*np.sqrt(q)
        df['carry']=c*(12*q/252)
        df['forward']=f*(12*q/252)
        df['forward_jump']=forward_jump
        df['roll_bin']=bins
        df['switched']=switches.ne(switches.shift(-q))
        df['fixed_contract']=mark(x,x.PRICE_CONTRACT,q)-price
        df['active_quote']=price.shift(-q)-price
        df['train_drift_fixed_contract']=q*drifts['fixed_contract']
        df['train_drift_active_quote']=q*drifts['active_quote']
        df['split']='unused'
        df.loc[train & due.dt.year.le(2019),'split']='train'
        for y in (2020,*YEARS):
            df.loc[date.dt.year.eq(y)&due.dt.year.eq(y),'split']='validation' if y==2020 else 'test'
        df['year']=date.dt.year
        df=df.loc[df.split!='unused'].dropna(subset=["h1","h5","h22","scale","carry","forward","roll_bin","active_quote"]).copy()
        out.append(df.reset_index(drop=True))
    return pd.concat(out,ignore_index=True),dict(asset=asset,weekday_observations=len(x),first=x.index.min(),last=x.index.max())
