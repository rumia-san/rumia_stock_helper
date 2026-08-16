# Rumia Stock Helper

A股 / ETF / 指数动量监测系统：以相对强度（RS）、加速度、低波动、距高回撤等正交算子对全市场标的打分，输出相对强势且风险可控的候选池，供人工二次挑选。

数据源：[TickFlow](https://tickflow.org) 免费版（无需 API Key，每分钟限 60 次请求，脚本对批量调用已做限流自动重试）。

## 安装

```bash
pip install -r requirements.txt
```

## 使用

### 全 A 股动量选股（完整版）

```bash
python stock_rs_full.py
```

扫描全 A 股（CN_Equity_A，5500+ 只），四个正交算子打分，输出两张表（全部 / 剔除高波）各前 50 只：
- **相对强度 RS120**：`ln(C/C_120) - ln(I/I_120)`，相对中证全指(000985)的 120 日对数超额收益；
- **加速度 ACC**：`RS60(t) - RS60(t-60)`，动量斜率/拐点；
- **低波动**：近 60 日年化波动率取负；
- **距高回撤 dd60**：距近 60 日高点回撤越大分越低（拦截已调头/超回调）。

四个因子均对 `ln(总市值)` 横截面回归做**市值中性化**，robust_z 归一后按 `0.40/0.25/0.20/0.15` 加权。含 `⚠️高波`（第90分位）、`↘破位`（dd60>20% 且近10日<-3%）、`🔥连板`（≥4 板，前 3 板免费后每板罚 0.15 分）三种警示。

### 全 A 股动量梯队（10%~20%）

```bash
python stock_rs_tier.py
```

不含低波动因子，按 RS120/加速度/距高回撤（`0.50/0.30/0.20`，均市值中性化）打分，输出动量分排名第 **10%~20% 梯队**（TIER_LO~TIER_HI）的前 30 名，附全池名次与警示。

### 沪深 ETF 动量选池

```bash
python stock_rs_etf.py
```

扫描全部 CN_ETF（1500+ 只），沿用四因子打分（`0.40/0.25/0.20/0.15`），**不做规模中性化**（ETF 规模非可定价风格维度）。过滤债类/货币/现金类，按主题去重后输出两张表各前 50 只，含 `⚠️高波`/`↘破位`/`↗超买`（布林 %B>1）警示。

### 指数动量选池（长周期）

```bash
python index_rs.py
```

扫描全部 CN 指数（611 只），与 ETF 版相同的四因子+两表+警示。过滤债券类指数与近乎走平的 `INDEX_EXCLUDE_SYMBOLS` 名单，按主题去重。含 `↗超买` 布林 %B 警示。

### 指数动量选池（短周期）

```bash
python index_rs_short.py
```

短线动量：近10日涨幅 / 短相对强度 RS20 / 短加速度 / 贴近20日高点（`0.35/0.25/0.20/0.20`）。不把低波纳入评分（短线动量标的波动天然高），仅保留 `⚠️高波` 警示；短周期破位判据 `dd20>15% 且近5日<-3%`。按主题去重输出两表各前 30 只。

### ETF 超卖反弹

```bash
python etf_oversold.py
```

扫描全部 CN_ETF，按近20日跌幅 / RSI(14) / 60日乖离率 / 缩量计算超卖分（`0.40/0.35/0.25`），主题去重后输出前 30 只超卖候选，标注 `⚠️深度`/`🌡超卖` 与 RSI/月跌/破MA 信号。

### ETF 动量排序（旧版）

```bash
python etf_momentum.py
```

按 60 天夏普 + 5 日涨幅（robust_z 归一）评分，标注 RSI(14) 超买（>70）/超卖（<30）。

### 指数扫描（旧版）

```bash
python index_scan.py
```

按 60 天夏普 + 10 日涨幅 + 拥挤度 robust_z 评分，过滤债类指数，按主题去重。

### 自选股拥挤度监控

```bash
python stock_congestion.py
```

监控自选股（环境变量 `STOCKS` 逗号分隔）的成交额拥挤度（EMA20/EMA120），附带历史百分位参考。

### 市场集中度（成交额前5%占比）

```bash
python market_concentration.py
```

扫描全 A 股（CN_Equity_A）近30日成交额，逐日计算「成交额排名前5%个股合计 / 全市场总成交额」的市场集中度，输出最新值 + 近20个交易日趋势表。集中度越高代表资金越聚集于头部个股（结构性行情），回落则资金扩散/轮动。

### 中证800动量选股（旧版）

```bash
python stock_rs.py
```

以按总市值取全 A 前 800 只作为中证800代理，三因子（RS120/ACC/低波动，`0.5/0.3/0.2`）市值中性化打分，输出前 30 只。

## 目录结构

- `rs_lib.py` — 公共纯函数库（无网络依赖）：`with_rate_retry` / `robust_z` / `neutralize` / `norm_minmax` / `calc_rsi` / `board_limit` / `excess_log_ret` / `momentum_factors` / `bollinger_pct_b` / `count_limit_boards` / 主题提取与债类过滤 / `INDEX_EXCLUDE_SYMBOLS` 等
- `rs_data.py` — TickFlow 网络层：`fetch_universe` / `fetch_shares` / `fetch_klines` / `fetch_benchmark_log_ret`（返回基准日对数收益）
- `table.py` — 表格打印 `print_table`
- `stock_rs_full.py` — 全 A 股动量选股（生产用）
- `stock_rs_tier.py` — 全 A 股动量梯队（生产用）
- `stock_rs_etf.py` — ETF 动量选池（生产用）
- `index_rs.py` / `index_rs_short.py` — 指数动量选池 长/短周期（生产用）
- `etf_oversold.py` — ETF 超卖反弹（生产用）
- `etf_momentum.py` / `index_scan.py` / `stock_rs.py` — 旧版策略脚本
- `stock_congestion.py` — 自选股拥挤度
- `market_concentration.py` — 市场集中度（成交额前5%占比）
- `temp/` — 实验脚本（不提交）
