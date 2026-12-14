import json
from datetime import timedelta
import pandas as pd
import streamlit as st
from market import ROOT, CACHE, POOL, now, read, update
from engine import simulate,metrics,actions

st.set_page_config(page_title="ETF 轮动研究室",page_icon="📈",layout="wide")
st.markdown("""<style>
.block-container {max-width:1180px;padding-top:2.6rem}
[data-testid=stMetric]{background:#eff6f7;color:#153e47;border-radius:12px;padding:12px 18px}
[data-testid=stMetric] label p{color:#2a5960}
h1,h2,h3{letter-spacing:.01em}
</style>""",unsafe_allow_html=True)
st.caption("A 股  /  场内股票 ETF      ·      V1.2      ·      本地研究与手动复核")
st.title("ETF 策略研究室")
st.write(f"跟踪 {len(POOL)} 只 ETF · 20 日预测与周一轮动分开评估 · 仅模拟，不连接券商。")
def refresh():
    st.session_state.pop('review',None)
    try:
        with st.spinner("正在核对腾讯与新浪的日线…"):
            update()
        st.session_state["error"]=""
        st.session_state["checked"]=str(now())[:19]
    except Exception as exc:
        st.session_state["error"]=str(exc)

left,right=st.columns([1,3])
first="opened" not in st.session_state
st.session_state.opened=True
if left.button("更新并核对行情",type="primary") or (first and (not CACHE.exists() or
        (now().weekday()<5 and now().hour>=16 and
         pd.Timestamp(CACHE.stat().st_mtime,unit="s",tz="UTC").tz_convert("Asia/Shanghai").date()<now().date()))):
    refresh()
if st.session_state.get("error"):
    st.error("更新失败，暂停生成清单。旧缓存仅供复盘。"+st.session_state["error"])
try:
    p=read()
except Exception as exc:
    st.error("没有有效缓存，请重新更新。"+str(exc))
    st.stop()
clock=now()
asof=p.index[-1].date()
right.write(f"数据截至 {asof}　·　{len(p)} 个交易日　·　北京时间 16:00 后更新")
tab,h,log=simulate(p)
day=log.iloc[-1,0]
cash=1-tab["目标权重"].sum()
picks=tab.index[tab["目标权重"]>0]
def active(clock,day,asof):
    return day==asof and ((clock.date()==day and clock.hour>=16) or
                         (clock.date()==day+timedelta(days=1) and clock.hour<15))
live=active(clock,day,asof) and not st.session_state.get("error")
ml,night,robot,a,b,c,d=st.tabs(["训练与预测","夜间训练","持仓分析","周一轮动","人工复核","周策略回测","因子课堂"])
with night:
    from lab import night_status
    night_status(asof)
with ml:
    from lab import display
    display(p,st.session_state.get("error"))
with a:
    cols=st.columns(4)
    for c,k,v in zip(cols,["最近信号日","通过筛选","模型现金占比","历史最大回撤"],[str(day),f"{len(picks)} / 3",f"{cash:.1%}",f"{metrics(h).iloc[0,2]:.1%}"]):
        c.metric(k,v)
    if not live:
        st.warning("仅供复盘。清单仅在信号周一 16:00 至次日 15:00 前开放，休市不顺延。请核实交易日和缓存日期。")
    else:
        st.info("已进入复核窗口。请核对下一交易日是否开市、最新报价与可用份额。模型假设下一交易日收盘成交。")
def show(frame):
    fmt={k:"{:.2%}" for k in frame.select_dtypes("number") if k!="收盘价"}
    if "收盘价" in frame: fmt["收盘价"]="{:.3f}"
    st.dataframe(frame.style.format(fmt),use_container_width=True)
def csv(df):
    return df.to_csv().encode("utf-8-sig")
with a:
    st.subheader(f"{day}  ·  周一收盘排名")
    st.caption("得分 = 30% × 20日涨幅 + 40% × 60日涨幅 + 30% × 120日涨幅。按得分排序，再检查趋势。")
    show(tab)
    st.write("入选后每只分配 1/3，剩余为现金。得分用于排序，不能当作预期收益。")
    st.download_button("导出本期排名",csv(tab),f"ranking-{day}.csv")
    with st.expander("查看 ETF 池及行情来源"):
        st.write("宽基覆盖沪深300、中证500、上证50、创业板和科创50，另含证券、银行、军工和机器人主题。固定池可能有选择偏差，行业与宽基持仓也可能重叠。")
        st.write("腾讯财经前复权日线，未返回复权序列时使用其普通日线。新浪财经核对日期与最后一日收盘价，其他历史价格未逐日核验。")
        st.dataframe(p.tail(10),use_container_width=True)
        st.download_button("下载本地日线",csv(p),"prices.csv")
with b:
    st.subheader("周一轮动 · 按你的实际持仓计算差额")
    st.caption("此处只使用原周频动量规则，不采用机器学习预测。")
    st.caption("持仓分析页单独跟踪。只有明确纳入轮动资金的部分才在这里填写权重。")
    st.write("只填分给本策略的资金。以该资金的当前总市值为分母，含现金。池外资产请单独管理。")
    record=ROOT/"reviews.jsonl"
    with st.form("positions"):
        grid=st.columns(4)
        weights={code:grid[i%4].number_input(f"{code} {name}（%）",0.,100.,0.,.1,key=code)/100 for i,(code,name) in enumerate(POOL.items())}
        ok=st.checkbox("我已核对持仓，全部为 0 表示本策略目前空仓")
        submit=st.form_submit_button("生成复核清单",disabled=not live)
    if submit:
        st.session_state.pop("review",None)
        if not ok:
            st.warning("请先核对持仓。")
        else:
            try:
                actions(tab,weights)
                st.session_state.review=(str(day),weights)
            except ValueError as exc:
                st.error(str(exc))
    saved=st.session_state.get("review")
    if live and saved and saved[0]==str(day):
        actual=saved[1]
        plan=actions(tab,actual)
        st.caption("下表基于上次提交的持仓。修改输入后需再次生成。差额为目标减实际，占策略总资产的比例。")
        if plan.empty: st.success("空仓且没有入选标的，无需调整。")
        else: show(plan)
        st.write(f"现金占比　{1-sum(actual.values()):.2%} → {cash:.2%}")
        st.warning("按权重模拟，未校验可卖份额、最小委托量、费用、停牌及涨跌停。微小差额也可能产生信号。")
        st.download_button("下载复核清单",csv(plan),f"review-{day}.csv")
        decision=st.radio("记录决定",["暂不执行","已复核，准备自行处理"],horizontal=True)
        if st.button("保存记录到本机（不会下单）"):
            with record.open("a",encoding="utf8") as out:
                out.write(json.dumps(dict(time=str(now()),signal=str(day),decision=decision,positions=actual,target=tab["目标权重"].to_dict()),ensure_ascii=False)+"\n")
            st.success("已记录，不改变实际持仓。")
    if record.exists():
        with st.expander("本地复核记录"):
            st.text(record.read_text(encoding="utf8")[-3000:])
with c:
    st.subheader("同一时期，与持有沪深300ETF比较")
    fee=st.select_slider("每笔买卖的单边成本",options=[0,5,10,20,30],value=10,format_func=lambda x:f"{x/100:.2f}%")
    _,hist,_=simulate(p,fee/10000)
    st.caption(f"{h.index[0].date()} 至 {asof} · 周一收盘计算，下一交易日收盘换仓 · 初始净值 1 · 年化按 252 个交易日")
    show(metrics(hist))
    st.line_chart(hist.iloc[:,:2],color=["#097569","#b66828"])
    st.caption("现金利息按零计，基准首次建仓也扣费。简化模拟忽略最低佣金、整手、冲击、停牌和无法成交。历史结果不代表未来。")
    st.download_button("导出净值和换手",csv(hist),f"nav-{fee}bp.csv")
    st.subheader("每期模型目标")
    show(log.iloc[::-1])
    st.download_button("导出历史信号",csv(log),"signals.csv")
with d:
    st.subheader("为什么这只 ETF 排在这里？")
    code=st.selectbox("选择代码",list(tab.index),format_func=lambda x:x+" "+POOL[x])
    r=tab.loc[code]
    series=p.loc[:str(day),code]
    st.write(f"20 日前价格为 {series.iloc[-21]:.3f}，信号日价格为 {series.iloc[-1]:.3f}。两者相除再减 1，得到 {r['20日']:.2%}。")
    st.write(f"加权得分 = 0.3 × ({r['20日']:.2%}) + 0.4 × ({r['60日']:.2%}) + 0.3 × ({r['120日']:.2%}) = {r['得分']:.2%}。")
    st.write(f"价格相对 60 日均线偏离 {r['偏离60日均线']:.2%}。得分与偏离都要大于零，合格者取前三。本期判定为「{r['判定']}」。")
    st.line_chart(pd.DataFrame({"收盘":series,"60日均线":series.rolling(60).mean()}).tail(150))
    st.write("练习一：切换到另一只基金，看看短期上涨为何未必入选。")
    st.write("练习二：到历史回测页把成本从 0 调至 0.30%，比较累计收益和最大回撤。最大回撤表示从过去高点到之后低点的最大跌幅。")
    st.write("练习三：对照连续两周的目标。入选名单相同也可能需要调仓，因为涨跌会改变持仓占比。")

with robot:
    from model import account
    position=account()
    if not position:
        st.info("未配置本地持仓，可使用训练和回测功能。")
        st.stop()
    code=position["code"]
    st.subheader(f"{POOL[code]}  ·  {code}")
    st.write("独立记录持仓与成本，市场价格按最近一次更新计算。")
    st.caption("独立观察仓，不自动填入轮动账户。下面的修改仅用于当前页面试算，重开后恢复本地记录。")
    col1,col2=st.columns(2)
    shares=col1.number_input("持仓份额（100 份为 1 手）",min_value=0,value=position["shares"],step=100)
    cost=col2.number_input("每份成本（元）",min_value=.001,value=position["cost"],step=.001,format="%.8f")
    prices=p[code]
    last=prices.iloc[-1]
    st.write(f"{asof} 收盘 {last:.3f} 元　·　{shares:,} 份，折合 {shares/100:g} 手")
    for column,title,value in zip(st.columns(4),["成本（元）","市值（元）","浮动盈亏（元）","持仓收益率"],
        [f"{shares*cost:,.2f}",f"{shares*last:,.2f}",f"{shares*(last-cost):+,.2f}",f"{last/cost-1:+.2%}" if shares else "—"]):
        column.metric(title,value)
    st.caption("默认含两笔买入费用，未计未来卖出费用和分红。试算成本线仅供对照。")
    if last<cost and shares:
        st.write(f"从收盘价涨到每份成本还需 {cost/last-1:.2%}。涨幅按当前价格计算，亏损比例按买入成本计算。")
    st.line_chart(pd.DataFrame({"收盘价":prices,"60日均线":prices.rolling(60).mean(),"成本参考":cost}).tail(150))
    st.subheader(f"{day} 轮动信号 · 排名 {tab.index.get_loc(code)+1}/{len(tab)}")
    show(tab.loc[[code]])
    st.write("轮动模型按动量和趋势筛选，不考虑个人买入价。未入选只表示本期未达到筛选条件，不代表长期持仓必须卖出。")
    snap=position["snapshot"]
    st.subheader("两笔买入复盘 · 截至 "+snap["date"])
    trades=pd.DataFrame(position["buys"])
    trades["paid"]=(trades.price*trades.shares+trades.fee).round(2)
    ref=snap["market_value"]/snap["shares"]
    trades["pl"]=(ref*trades.shares-trades.paid).round(2)
    st.dataframe(trades.rename(columns=dict(time="成交时间",price="买入价",shares="份额",fee="买入费用",paid="含费支出",pl="快照盈亏")).style.format({"买入价":"{:.3f}","买入费用":"{:.2f}","含费支出":"{:.2f}","快照盈亏":"{:+.2f}"}),hide_index=True,use_container_width=True)
    first,second=trades.iloc[0],trades.iloc[1]
    st.write(f"如果第二笔 {second.paid:,.2f} 元保留为现金，首笔盈亏为 {first.pl:+.2f} 元。两次都买入的合计盈亏为 {trades.pl.sum():+.2f} 元。")
    st.caption("按实际成交日期比较累计浮盈亏（元），现金无利息。固定快照独立于上方试算。")
    period=prices.loc[first.time[:10]:snap["date"]]
    if len(period) and str(period.index[0].date())==first.time[:10] and str(period.index[-1].date())==snap["date"]:
        base=period*first.shares-first.paid
        extra=(period*second.shares-second.paid).where(period.index>=pd.Timestamp(second.time[:10]),0)
        st.line_chart(pd.DataFrame({"两笔买入":base+extra,"只买第一笔":base,"盈亏平衡":0}))
    total=snap["total"]
    held=snap["market_value"]
    basis=snap["shares"]*snap["cost"]
    st.subheader(f"账户压力测试 · {snap['date']} 快照")
    st.caption("按你提供的历史账户数字计算，独立于上方试算和后续行情。假设持仓份额和其他余额不变，不计新增费用及分红。")
    for col,label,value in zip(st.columns(3),["账户总资产","机器人 ETF 占比","其他余额（不一定可用）"],
                               [f"{total:,.2f} 元",f"{held/total:.2%}",f"{total-held:.2f} 元"]):
        col.metric(label,value)
    shock=st.slider("相对快照，ETF 累计涨跌幅（%）",-50,50,-10,1)
    change=held*shock/100
    st.write(f"若 ETF 变动 {shock:+d}%，账户变动 {change:+,.2f} 元（{change/total:+.2%}），总资产约 {total+change:,.2f} 元。")
    st.write(f"此时这笔持仓相对成本的盈亏为 {held+change-basis:+,.2f} 元。回到每份 {snap['cost']:.6f} 元时，账户约为 {basis+total-held:,.2f} 元。")
    st.caption("情景试算没有预测概率。持仓盈亏不含此前已卖出交易的盈亏，账户总资产也不等于历史投入本金。")
