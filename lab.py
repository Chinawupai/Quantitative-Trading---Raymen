import json
import pandas as pd
import streamlit as st
from model import run, audit, ROOT
from research import ledger

def display(p,error):
    folder=ROOT/"trained"
    st.subheader("20 日收益预测 · 研究版")
    st.caption("① 多只 ETF 联合训练　② 按时间验证　③ 生成预测　④ 用持仓检验。买入时间只用于选取复盘日，成本和份数不进模型。")
    if st.button("用已核对行情重新训练并预测",disabled=bool(error)):
        try:
            with st.spinner("重新拟合各期模型，检查历史信号…"):
                run()
            st.success("训练完成，同日首次预测记录保留。")
        except Exception as exc:
            st.error(str(exc))
            return
    if not (folder/"meta.json").exists():
        st.info("请先训练模型。")
        return
    meta=json.loads((folder/"meta.json").read_text(encoding="utf8"))
    stale=meta["date"]!=str(p.index[-1].date()) or bool(error)
    if stale: st.warning("行情与报告未同步。下方仅供历史复盘，请核对行情并重新训练。")
    def load(name):
        return pd.read_csv(folder/(name+".csv"),index_col=0)
    scores=load("scores")
    stats=load("performance")
    report=pd.read_csv(folder/"predictions.csv",dtype={"代码":str})
    latest=report[report.信号日==meta["date"]].sort_values("排名")
    from model import account
    position=account()
    code=position.get("code",str(p.columns[0]))
    cases=report[(report.代码==code)&report.案例]
    history=report[(report.代码==code)&report.定期&report.实际.notna()]
    row=latest[latest.代码==code].iloc[0]
    hit=(history.预测.gt(0)==history.实际.gt(0)).sum()
    mae=(history.预测-history.实际).abs().mean()
    st.write(f"**{meta['date']}　·　{row.名称} {code}**　　{meta['model']}，从下一交易日收盘开始计 20 个交易日。")
    for col,name,value in zip(st.columns(4),["模型估计","原始排名","历史方向正确","该基金平均绝对误差"],
          [f"{row.预测:+.2%}",f"{row.排名} / {len(latest)}",f"{hit} / {len(history)}",f"{mae*100:.2f} 个百分点"]):
        col.metric(name,value)
    if stats.iloc[0,0]<=stats.iloc[1,0] or scores.iloc[-1,3]>=scores.iloc[-1,4]:
        st.warning("未通过基准比较。组合收益未超过动量，或预测误差未低于恒预测零。当前输出仅供观察，不用于复核清单。")
    st.caption(f"最新信号为每日观察值。距下次定期打分还有 {meta['next_in']} 个交易日。模拟权重是假设当日重排的目标，未考虑取整。")
    def table(df,fields):
        st.dataframe(df.style.format(fields,na_rep="待验证"),use_container_width=True)
    st.markdown("#### 01　模型如何选择")
    st.write(f"最新训练使用 {meta['samples']:,} 条 ETF 日样本，日期重叠、标的相关。2024 年比较平均排名相关性，数值较高者进入 2025 年起的滚动测试。")
    table(scores,{n:"{:.2%}" for n in scores.columns[2:]}|{"平均排名相关":"{:+.3f}"})
    with st.expander("读懂训练和回测"):
        st.write("输入为"+"、".join(meta["features"])+"。将同一天的 9 只 ETF 放在同一时间段。只用信号日收盘前已走完的标签，最新训练特征截止 "+latest.iloc[0].最后训练特征日+"。")
        st.write("每 20 个交易日重训。平均排名相关是预测与实际收益排名的 Spearman 相关系数均值，接近零说明排序能力弱。方向按正和非正分类。预测误差越小越好。")
        st.write("历史期间已看过，样本外仅指各期拟合未使用未来标签。固定池有选择偏差，近年行业风格未必重复。")
    st.markdown("#### 02　策略扣费后结果")
    curves=load("assets")
    st.caption(f"{curves.index[0]} 至 {curves.index[-1]} · 初始 {curves.iloc[0,0]:,.0f} 元 · 买卖每笔按万三、最低 5 元假设 · 100 份取整 · 不计现金利息、滑点、成交失败。复权价模拟成交可能与实际价格不同。")
    table(stats,{"累计收益":"{:+.2%}","最大回撤":"{:.2%}","费用":"{:.2f}"})
    curves.index=pd.to_datetime(curves.index)
    st.line_chart(curves,height=245)
    st.caption("两种轮动均要求评分为正且站上 60 日均线，最多前两只各 40%，空位留现金。动量用过去 20 日涨幅打分。基准一次买入 510300。净值含最新未走完的持仓，预测指标只统计完整期。")
    st.caption("验证和回测有参考价值，但未经未来实盘验证。方法参考 [Qlib 研究工作流](https://github.com/microsoft/qlib/blob/main/docs/component/workflow.rst) 和 [VectorBT 回撤分析](https://vectorbt.dev/api/generic/drawdowns/)，模型由 scikit-learn 训练。")
    st.markdown("#### 03　九只 ETF 同期预测")
    fmt={n:"{:+.2%}" for n in ["预测","实际","偏离均线","模拟权重"]}
    table(latest.set_index("代码")[["名称","排名","预测","偏离均线","模拟权重"]],fmt)
    if not position:
        return
    st.markdown("#### 04　用历史买入检验")
    st.caption("用买入前一交易日作信号日，实际收益从买入当天收盘计算，不含交易费。非定期日只做独立复盘，不额外计入组合回测。")
    table(cases.set_index("信号日")[["起算日","结束日","定期","排名","预测","实际","偏离均线","模拟权重"]],fmt)
    st.write("观察预测方向是否正确，再看均线过滤如何改变模拟权重。两者分开评价。")
    if not stale:
        price_panel=load_prices()
        path=ledger(position,price_panel[code])
        st.caption(f"按真实成交和买入费用计算，最新浮动盈亏 {path.pl.iloc[-1]:+,.2f} 元，持有期间最差收盘盈亏 {path.pl.min():+,.2f} 元（{path.pl.idxmin().date()}）。")
        with st.expander("逐期测试与从今天开始的预测存档"):
            table(history.set_index("信号日")[["预测","实际","排名","模拟权重"]],fmt)
            paper=audit(price_panel)
            st.write("仅记录每个训练日第一次生成的观察预测，更新并重训后，满 21 个交易日自动对照实际结果。")
            table(paper[paper.代码==code].set_index("信号日"),fmt)
    st.download_button("下载全部历史预测及实际收益",(folder/"predictions.csv").read_bytes(),"predictions.csv")

def load_prices():
    return pd.read_csv(ROOT/"training_prices.csv",index_col=0,parse_dates=True)

def night_status(asof):
    st.subheader("GRU 与 LSTM · 夜间训练")
    st.caption("运行 overnight.cmd 后，在此刷新页面查看进度。试跑与正式结果分开，预测仅供研究。")
    current=ROOT/"runs"/"current.json"
    if not current.exists():
        st.info("正式训练尚未启动。双击 overnight.cmd 即可开始。")
        return
    path=current.parent/json.loads(current.read_text())/"full"
    if not (path/"progress.json").exists():
        st.info("等待首个训练任务完成")
        return
    progress=json.loads((path/"progress.json").read_text(encoding="utf8"))
    st.progress(progress["completed"]/progress["total"],text=f"{progress['completed']} / {progress['total']} · {progress['device']} · 最后完成 {progress['step']}")
    if not (path/"summary.json").exists():
        st.caption("中断后可重新运行相同命令续跑。进度代表已完成任务，无法确认进程仍在运行。")
        return
    info=json.loads((path/"summary.json").read_text(encoding="utf8"))
    if str(asof)!=info["date"]: st.warning("报告日期与行情不同，以下为历史结果。")
    st.write(f"{info['date']} · {info['model'][0]} · 序列长度 {info['model'][1]} · 隐藏维度 {info['model'][2]} · 完整测试 {info['periods']} 期")
    st.write(f"平均绝对误差 {info['MAE']:.2%}，恒预测零的误差 {info['zero_MAE']:.2%}，排名相关 {info['rank_IC']:.3f}")
    pred=pd.read_csv(path/"forecast.csv",dtype={"code":str}).rename(columns={"code":"代码","estimate":"预测收益","MAE":"历史平均绝对误差"})
    st.dataframe(pred.set_index("代码").style.format("{:.2%}"),use_container_width=True)
    st.dataframe(pd.read_csv(path/"backtest.csv",index_col=0).style.format({"return":"{:.2%}","drawdown":"{:.2%}"}),use_container_width=True)
