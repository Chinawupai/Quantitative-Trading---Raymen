"""下载全部标的，校验通过后整体替换缓存。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "close.csv"
POOL = {"510300":"沪深300", "510500":"中证500", "510050":"上证50", "159915":"创业板",
        "588000":"科创50", "512880":"证券", "512800":"银行", "512660":"军工", "562500":"机器人ETF华夏"}
def now():
    return datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)

def fetch(code):
    symbol = ("sz" if code.startswith("1") else "sh") + code
    with requests.Session() as client:
        client.mount("https://", HTTPAdapter(max_retries=Retry(total=2,backoff_factor=.5,status_forcelist=[502,503,504])))
        def get(url, **params):
            r = client.get(url, params=params, timeout=(5,12))
            r.raise_for_status()
            return r.json()
        block = get("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
                    param=f"{symbol},day,,,640,qfq")["data"][symbol]
        rows = block.get("qfqday") or block["day"]
        p = pd.Series([float(a[2]) for a in rows], index=pd.to_datetime([a[0] for a in rows]),name=code)
        raw = get("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
                  symbol=symbol,scale=240,ma="no",datalen=1023)
        s = pd.DataFrame(raw).set_index("day")
        s.index = pd.to_datetime(s.index)
        if not p.index.equals(s.index[-len(p):]) or not p.index.is_unique:
            raise ValueError(f"{code} 两个来源的日期不一致")
        if abs(p.iloc[-1]-float(s.close.iloc[-1])) > .0051 or float(s.volume.iloc[-1]) <= 0:
            raise ValueError(f"{code} 最新价格不一致或没有成交")
        p.iloc[-1] = float(s.close.iloc[-1])
        return p

def validate(p):
    if list(p.columns)!=list(POOL) or len(p)<500 or not p.index.is_unique or not p.index.is_monotonic_increasing:
        raise ValueError("行情列、长度或交易日顺序异常")
    if not np.isfinite(p.values).all() or (p<=0).any().any() or p.pct_change().abs().max().max()>.22:
        raise ValueError("行情缺失、非正或单日变动超过22%，请核查复权")
    if (p.index.dayofweek>4).any() or p.index[-1].date()>now().date():
        raise ValueError("交易日期异常")
    return p

def read():
    return validate(pd.read_csv(CACHE,index_col=0,parse_dates=True))

def update():
    with ThreadPoolExecutor(4) as pool:
        series = list(pool.map(fetch, POOL))
    p = pd.concat(series,axis=1).loc[max(x.index[0] for x in series):]
    validate(p)
    clock = now()
    if p.index[-1].date()==clock.date() and clock.hour<16:
        raise ValueError("16:00 前不接收当日日线，请收盘后再更新")
    if CACHE.exists() and p.index[-1]<read().index[-1]:
        raise ValueError("数据源日期倒退，保留原缓存")
    import tempfile
    with tempfile.NamedTemporaryFile(dir=ROOT,delete=False,mode="w",newline="",suffix=".tmp") as tmp:
        p.to_csv(tmp,index_label="date")
    Path(tmp.name).replace(CACHE)
    return p

if __name__=="__main__":
    print(update().tail())


def combine(old,new,limit=.115):
    for s in (old,new):
        if not s.index.is_unique or not s.index.is_monotonic_increasing or not np.isfinite(s).all() or (s<=0).any():
            raise ValueError("历史序列有重复、缺失或价格异常")
    start,end=max(old.index[0],new.index[0]),min(old.index[-1],new.index[-1])
    a,b=old.loc[start:end],new.loc[start:end]
    if len(a)<5 or not a.index.equals(b.index) or not np.allclose(a,b,atol=.00001):
        raise ValueError("历史行情重叠期不匹配，暂停拼接，请核对复权或行情修订")
    joined=pd.concat([old.loc[old.index<start],new])
    if joined.pct_change().abs().max()>limit or joined.index.to_series().diff().max()>pd.Timedelta(days=14):
        raise ValueError("检测到异常跳价或日期间隔")
    return joined
