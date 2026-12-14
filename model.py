"""ETF 横截面预测、时间切分和交易仿真。仅本机执行。"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from market import ROOT, POOL, read, validate
from market import combine

H=20
NAMES=["岭回归","梯度提升树"]
PANEL=ROOT/"training_prices.csv"
def account():
    path=ROOT/"position.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}

def panel():
    base=validate(pd.read_csv(PANEL,index_col=0,parse_dates=True))
    recent=read()
    if recent.index[-1]<base.index[-1]: raise ValueError("行情日期倒退")
    # 腾讯的最近一根 K 线可能只有两位小数。只允许上期最后一天在半分以内修订。
    last=base.index[-1]
    if last in recent.index and last<recent.index[-1]:
        for c in POOL:
            if abs(base.at[last,c]-recent.at[last,c])<=.0051:
                base.at[last,c]=recent.at[last,c]
    return validate(pd.concat([combine(base[c],recent[c],.22) for c in POOL],axis=1))

def design(p):
    r=p.pct_change()
    x={f"动量{i}":p.pct_change(i) for i in [5,20,60,120]}
    x.update({"偏离均线":p/p.rolling(60).mean()-1,"距60日高点":p/p.rolling(60).max()-1,
              "波动20":r.rolling(20).std(),"波动60":r.rolling(60).std(),
              "相对强度":x["动量20"].sub(x["动量20"].mean(axis=1),axis=0)})
    return list(x),np.stack([v.values for v in x.values()],axis=2), (p.shift(-H-1)/p.shift(-1)-1).values

def fit_at(x,y,i):
    end=i-H-1
    train=x[120:end+1].reshape(-1,x.shape[-1])
    label=y[120:end+1].ravel()
    if len(train)==0 or not np.isfinite(label).all():raise ValueError("训练集为空或标签不完整")
    models=[make_pipeline(StandardScaler(),Ridge(alpha=500)),
        HistGradientBoostingRegressor(max_iter=45,max_leaf_nodes=7,learning_rate=.04,
          min_samples_leaf=60,l2_regularization=1,early_stopping=False,random_state=17)]
    return [m.fit(train,label) for m in models]

def rank_ic(a,b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())

def target(scores,trend):
    selected=np.flatnonzero((scores>0)&(trend>0))
    ordered=selected[np.argsort(-scores[selected],kind="stable")][:2]
    w=np.zeros(len(scores))
    w[ordered]=.40
    return w

def trade(p,weights,start,capital=10000,minimum=5):
    # 目标来自前一日。先卖后买，100 份为一手，费用从现金中扣除。
    cash=capital
    qty=np.zeros(len(p.columns),dtype=int)
    history=[]
    for i in range(start,len(p)):
        price=p.iloc[i].values
        value=cash+qty@price
        fees=0
        if i-1 in weights:
            w=weights[i-1]
            desired=(value*w/(100*price)).astype(int)*100
            for j in np.argsort(desired-qty):
                delta=desired[j]-qty[j]
                def fee(d):
                    return max(minimum,abs(d)*price[j]*.0003) if d else 0
                while delta>0 and delta*price[j]+fee(delta)>cash:
                    delta-=100
                cash-=delta*price[j]+fee(delta)
                fees+=fee(delta)
                qty[j]+=delta
        assert cash>=-1e-6 and (qty>=0).all()
        history.append([cash+qty@price,cash,fees])
    return pd.DataFrame(history,index=p.index[start:],columns=["资产","现金","费用"])

def summary(book):
    nav=book.资产/book.资产.iloc[0]
    return [nav.iloc[-1]-1,(nav/nav.cummax()-1).min(),book.费用.sum(),(book.费用>0).sum()]

def run():
    p=panel()
    names,x,y=design(p)
    dates=p.index
    valid=[i for i in range(dates.searchsorted("2024-01-01"),dates.searchsorted("2025-01-01")-H-1,H)]
    test=list(range(dates.searchsorted("2025-01-01"),len(p),H))
    position=account()
    cases=[dates.get_loc(pd.Timestamp(b["time"][:10]))-1 for b in position.get("buys",[]) if pd.Timestamp(b["time"][:10]) in dates and dates.get_loc(pd.Timestamp(b["time"][:10]))>150]
    current=len(p)-1
    predictions={}
    with threadpool_limits(limits=1):
        for i in sorted(set(valid+test+cases+[current])):
            fitted=fit_at(x,y,i)
            predictions[i]=[m.predict(x[i]) for m in fitted]
    complete=[i for i in test if i+H+1<len(p)]
    def report(ids,m):
        pred=np.array([predictions[i][m] for i in ids])
        truth=y[ids]
        return [len(ids),np.mean([rank_ic(a,b) for a,b in zip(pred,truth)]),
                np.mean((pred>0)==(truth>0)),np.mean(abs(pred-truth)),np.mean(abs(truth))]
    validation=[report(valid,m) for m in (0,1)]
    best=int(np.argmax([r[1] for r in validation]))
    result=report(complete,best)
    start=test[0]
    plans={i:target(predictions[i][best],x[i,:,4]) for i in test}
    momentum={i:target(x[i,:,1],x[i,:,4]) for i in test}
    allocation={start:(p.columns=="510300").astype(float)}
    books={name:trade(p,plan,start,position.get('capital',10000)) for name,plan in [("机器学习",plans),("20日动量",momentum),("沪深300ETF",allocation)]}
    forecast=[]
    for i in sorted(set(cases+test+[current])):
        scores=predictions[i][best]
        w=target(scores,x[i,:,4])
        for j,c in enumerate(p.columns):
            forecast.append([dates[i],dates[i-H-1],dates[i+1] if i+1<len(p) else pd.NaT,
               dates[i+1+H] if i+1+H<len(p) else pd.NaT,c,POOL[c],scores[j],y[i,j],x[i,j,4],w[j],i in test,i in cases])
    pred=pd.DataFrame(forecast,columns=["信号日","最后训练特征日","起算日","结束日","代码","名称","预测","实际","偏离均线","模拟权重","定期","案例"])
    pred["排名"]=pred.groupby("信号日")["预测"].rank(method="first",ascending=False).astype(int)
    report_data=pd.DataFrame(validation+[result],columns=["完整期数","平均排名相关","方向命中率","平均绝对误差","恒预测零的误差"],index=["验证 · "+n for n in NAMES]+["测试 · "+NAMES[best]])
    stats=pd.DataFrame([summary(b) for b in books.values()],index=books,columns=["累计收益","最大回撤","费用","成交日数"])
    curves=pd.DataFrame({name:b.资产 for name,b in books.items()})
    meta=dict(model=NAMES[best],date=str(dates[-1].date()),next_in=H-(current-test[-1]),features=names,samples=(current-H-120)*len(p.columns))
    # 文件仅保存本地训练产物，页面直接读取数值报告。
    out=ROOT/"trained"
    out.mkdir(exist_ok=True)
    joblib.dump(dict(model=fitted[best],meta=meta),out/"model.joblib")
    for name,frame in [("predictions",pred),("scores",report_data),("performance",stats),("assets",curves)]:
        frame.to_csv(out/(name+".csv"),encoding="utf-8-sig",index=name!="predictions")
    p.to_csv(PANEL,index_label="date")
    (out/"meta.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
    paper=out/"paper"
    paper.mkdir(exist_ok=True)
    snapshot=paper/(meta["date"]+".csv")
    if not snapshot.exists():
        pred.loc[pred["信号日"]==dates[-1]].to_csv(snapshot,index=False,encoding="utf-8-sig")
    return report_data,stats,meta

def audit(p):
    results=[]
    for f in sorted((ROOT/"trained"/"paper").glob("*.csv")):
        item=pd.read_csv(f,dtype={"代码":str})
        i=p.index.get_loc(pd.Timestamp(f.stem))
        item["经过交易日"]=len(p)-1-i
        if i+H+1<len(p):
            realized=p.iloc[i+H+1]/p.iloc[i+1]-1
            item["实际"]=item["代码"].map(realized)
            item["结束日"]=str(p.index[i+H+1].date())
        results.append(item[["信号日","代码","名称","预测","实际","经过交易日","结束日"]])
    return pd.concat(results,ignore_index=True)

if __name__=="__main__":
    for table in run(): print(table)
