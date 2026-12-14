from market import ROOT, read, validate, combine
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
def history(code):
    symbol=("sz" if code.startswith("1") else "sh")+code
    def part(a,b):
        url="https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        for n in range(3):
            try:
                r=requests.get(url,params={"param":f"{symbol},day,{a},{b},640,qfq"},timeout=16)
                obj=r.json()["data"][symbol]
                rows=obj.get("qfqday") or obj["day"]
                return pd.Series([float(x[2]) for x in rows],index=pd.to_datetime([x[0] for x in rows]),name=code)
            except Exception:
                if n==2:raise
    s=read()[code]
    while s.index[0]>pd.Timestamp("2021-12-29"):
        a=max(pd.Timestamp("2021-12-29"),s.index[0]-pd.Timedelta(days=760)).date()
        b=(s.index[0]+pd.Timedelta(days=45)).date()
        old=part(a,b)
        if old.index[0]>=s.index[0]: raise ValueError("无法向前补充历史")
        overlap=old.loc[s.index[0]:]
        print(code,len(old),old.index[0],len(overlap),(s.loc[overlap.index]-overlap).abs().max(),flush=True)
        s=combine(old,s,.22)
    return s
def build():
    with ThreadPoolExecutor(4) as pool:
        tasks=[pool.submit(history,c) for c in POOL]

    p=pd.concat([t.result() for t in tasks],axis=1)
    validate(p).to_csv(ROOT/"training_prices.csv",index_label="date")


if __name__=="__main__":
    build()
