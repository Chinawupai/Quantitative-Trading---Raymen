"""持仓分析。金额按成交记录计算，历史研究使用收盘价。"""
import pandas as pd

def ledger(position,prices):
    buys=pd.DataFrame(position["buys"])
    buys["date"]=pd.to_datetime(buys.time).dt.normalize()
    if (buys.shares<=0).any() or (buys.price<=0).any() or (buys.fee<0).any() or not buys.date.isin(prices.index).all():
        raise ValueError("请核查买入数量、价格、费用及交易日期")
    buys["paid"]=(buys.price*buys.shares+buys.fee).round(2)
    daily=buys.groupby("date")[["shares","paid"]].sum().cumsum()
    if daily.shares.iloc[-1]!=position["shares"] or abs(daily.paid.iloc[-1]-position["cost"]*position["shares"])>.005:
        raise ValueError("成交与持仓记录不一致，请先对账")
    track=daily.reindex(prices.loc[daily.index[0]:].index).ffill()
    track["value"]=track.shares*prices.reindex(track.index)
    track["pl"]=track.value-track.paid
    track["ratio"]=track.pl/track.paid
    return track
