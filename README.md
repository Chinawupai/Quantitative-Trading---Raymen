# ETF 策略研究室

基于日线的本地研究工具。周频动量、岭回归与梯度提升树、GRU 与 LSTM 各自评估。没有券商接口或自动交易。所有回测为历史模拟。

## 运行

Python 3.11 或 3.12。在基础环境安装依赖。序列训练还需 PyTorch，可将环境变量 ETF_TORCH_PYTHON 指向独立环境的 Python。默认优先使用基础环境下的 envs/pytorch，找不到时使用当前解释器。无 CUDA 时回退 CPU。

```sh
python -m pip install -r requirements.txt
python night.py --prepare
python night.py --smoke
python night.py
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8516
```

Windows 可双击 overnight.cmd 使用缓存训练，start.cmd 打开网页。缺少缓存时先下载行情，工作日建议北京时间 16 点以后执行。指定 --refresh 主动更新。行情来自腾讯与新浪的公开接口，网络、数据修订或接口变动可能导致失败。遇到历史重叠区间不一致时暂停，避免无声拼接错误。执行 python -m unittest 前先准备数据。

## 训练与核验

- night.py 整合数据检查、特征、按时间分段的训练验证、模型选择、测试期回测及最新预测。--smoke 用极少轮次验证流程，不参与正式排名。
- 每个样本输入截至信号日的九个收盘价衍生特征。预测标的是下一交易日收盘起的 20 日收益。每次拟合只使用标签已实现的训练样本。训练切片决定标准化参数。
- 正式版对 GRU、LSTM 组合输入长度 20/40/60 和隐藏维度 16/32，每组 3 个种子，固定训练 30 轮。按 2024 年验证集平均绝对误差选配置，2025 年起每 3 个完整持有期重拟合。最后按最新数据重新训练并保存三个种子的参数。
- 交易模拟比较同一完整区间的序列模型、20 日动量和持有宽基。轮动分数为正且高于 60 日均线时最多选两只，目标各 40%。模拟成交按 100 份取整，单边万三最低 5 元。复权价、固定候选池、缺少滑点及流动性约束会造成偏差。历史测试已被观察，不等同真实未来验证。
- 默认训练预算 8 小时，在每个子任务开始前检查。完成即停止。Ctrl+C 后再次执行原命令，从最后完成的子任务续跑。避免同时启动多份训练。数据或核心模型代码变化会产生新的目录。
- runs 下按指纹隔离正式 full 与试跑 smoke。progress.json 记录进度，validation.json 记录验证误差，summary.json、forecast.csv、backtest.csv 是最终报告。训练页内的重新训练按钮仅运行传统模型。序列模型结果在夜间训练页显示。
- 公开源码不含行情、模型、浏览记录、账户、成交或日志。position.json 可选，不提供时跳过私人复盘。请勿强制添加被忽略的本地文件。

研究思路参考 [Qlib](https://github.com/microsoft/qlib) 与 [VectorBT](https://github.com/polakowo/vectorbt)。模型由 scikit-learn 和 PyTorch 实现。
