"""策略只读收盘价，不访问网络、券商或用户账户。"""
import numpy as np
import pandas as pd
from market import POOL, ROOT, read

def factors(p):
    # 每一行只使用当日及之前的价格
    m20, m60, m120 = (p.pct_change(n) for n in (20,60,120))
    score = .3*m20 + .4*m60 + .3*m120
    trend = p / p.rolling(60).mean() - 1
    return m20,m60,m120,trend,score

def rank(p, f, i):
    table = pd.DataFrame(dict(zip(["20日","60日","120日","偏离60日均线","得分"],
                                  [x.iloc[i] for x in f])))
    table.insert(0,"标的",[POOL[c] for c in table.index])
    table.insert(1,"收盘价",p.iloc[i])
    table = table.sort_values("得分",ascending=False,kind="stable")
    eligible = (table["得分"]>0)&(table["偏离60日均线"]>0)
    table["判定"] = np.select([table["得分"]<=0,table["偏离60日均线"]<=0],
                              ["动量不足","未高于均线"],default="候补")
    chosen = table.index[eligible][:3]
    table.loc[chosen,"判定"]="入选"
    table["目标权重"] = (table["判定"]=="入选").astype(float)/3
    table.index.name="代码"
    return table

def simulate(p,fee=.001):
    f = factors(p)
    schedule = [i for i in range(120,len(p)) if p.index[i].weekday()==0]
    if len(schedule)<2:
        raise ValueError("可回测的周一过少")
    orders = {}
    records = []
    for i in schedule:
        tab = rank(p,f,i)
        w = tab["目标权重"].reindex(p.columns).values
        orders[i+1]=w
        records.append({"信号日":p.index[i].date(),"模拟成交日":str(p.index[i+1].date()) if i+1<len(p) else "待下一交易日",
                        "入选":" / ".join(tab.index[tab["目标权重"]>0]) or "空仓",
                        "现金":round(1-w.sum(),6)})
    start=schedule[0]
    nav=benchmark=1.
    pos=np.zeros(p.shape[1])
    history=[[nav,benchmark,0.]]
    daily=p.pct_change().values
    for i in range(start+1,len(p)):
        # 先结算旧组合当日收益，再按收盘价换仓
        ret = pos @ daily[i]
        nav *= 1+ret
        pos = pos*(1+daily[i])/(1+ret)
        turnover=0.
        if i in orders:
            turnover=np.abs(orders[i]-pos).sum()
            nav *= 1-fee*turnover
            pos=orders[i]
        if i==start+1:
            benchmark=1-fee
        else:
            benchmark*=1+daily[i,p.columns.get_loc("510300")]
        history.append([nav,benchmark,turnover])
    return rank(p,f,schedule[-1]),pd.DataFrame(history,index=p.index[start:],columns=["轮动","沪深300ETF","买卖金额占比"]),pd.DataFrame(records)

def metrics(h):
    nav=h.iloc[:,:2]
    return pd.DataFrame({"累计收益":nav.iloc[-1]-1,"年化收益":nav.iloc[-1]**(252/(len(nav)-1))-1,
                         "最大回撤":(nav/nav.cummax()-1).min(),"年化波动":nav.pct_change().std()*np.sqrt(252)})

def actions(target,actual):
    if set(actual)-set(POOL) or not all(np.isfinite(v) and 0<=v<=1 for v in actual.values()) or sum(actual.values())>1+1e-9:
        raise ValueError("持仓权重合计不能超过100%")
    t=target[["标的","目标权重"]].copy()
    t.insert(1,"实际权重",pd.Series(actual,dtype=float).reindex(t.index,fill_value=0.))
    t["差额"]=t["目标权重"]-t["实际权重"]
    t["信号"]=np.select([t["差额"]>.00005,t["差额"]<-.00005],["买入 / 增持","卖出 / 减持"],default="不变")
    return t[(t["目标权重"]>0)|(t["实际权重"]>0)].sort_values("差额")

if __name__=="__main__":
    p=read()
    tab,h,log=simulate(p)
    print(tab.to_string(),metrics(h),log.tail(),sep="\n")
    for name,data in [("ranking",tab),("history",h),("signals",log),("metrics",metrics(h))]:
        data.to_csv(ROOT/(name+".csv"),encoding="utf-8-sig",index=name!="signals")
