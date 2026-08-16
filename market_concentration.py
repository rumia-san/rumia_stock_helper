# -*- coding: utf-8 -*-
"""
market_concentration.py — 市场集中度：成交额排名前 TOP_PCT 的个股合计占全市场比重

=====================================================================
一、指标定义
=====================================================================
集中度 = Σ(当日成交额排名前 k 的个股成交额) / Σ(当日全市场成交额)
其中 k = max(1, ceil(TOP_PCT * N))，N = 当日有成交的股票家数。

用于衡量资金对头部个股的聚集程度：集中度越高，市场越依赖少数
个股贡献成交，通常对应结构性行情（少数权重/题材股带动），
集中度回落则意味资金面扩散/轮动。

=====================================================================
二、数据与口径
=====================================================================
- 数据源：免费版 TickFlow 日 K 线（amount 列即当日成交额）。
- 股票池：全部 A 股（CN_Equity_A），不剔除 ST / 次新股。
- 停牌股（成交额为 0 / 缺失）不参与当日有成交家数统计，自然排除。
- 集中度按交易日逐日计算，输出最新值 + 近 TREND_WINDOW 日趋势。

=====================================================================
三、运行方式
=====================================================================
    python market_concentration.py
=====================================================================
"""

import sys
import time
import numpy as np
import pandas as pd
from tickflow import TickFlow
from table import print_table
from rs_data import fetch_universe, fetch_klines

# =====================================================================
# 可调参数区
# =====================================================================
TOP_PCT = 0.05       # 成交额排名前 5% 视为"头部"
TREND_WINDOW = 20    # 输出趋势表的交易日数
N_DAYS = 30          # 每只拉取的日 K 根数（覆盖近 TREND_WINDOW 日并容纳停牌缺日）
CHUNK = 6000         # 单批拉取数量：一次到位拉全 A 股池

# =====================================================================
# 1. 数据获取
# =====================================================================
t_start = time.time()

with TickFlow.free() as tf:
    symbols = fetch_universe(tf, "CN_Equity_A", "① 获取全 A 股池共")
    dfs = fetch_klines(tf, symbols, N_DAYS, CHUNK, "② 日 K 线拉取完成，返回")

# =====================================================================
# 2. 拼接横截面成交额
# =====================================================================
frames = []
for sym, df in dfs.items():
    if df is None or len(df) == 0:
        continue
    df = df.sort_values("trade_date").reset_index(drop=True)
    part = df.loc[:, ["trade_date", "amount"]].copy()
    part["amount"] = pd.to_numeric(part["amount"], errors="coerce")
    part = part.dropna(subset=["amount"])
    if part.empty:
        continue
    part["symbol"] = sym
    frames.append(part)

long_df = pd.concat(frames, ignore_index=True)

# =====================================================================
# 3. 逐日计算集中度
# =====================================================================
def calc_conc(g):
    """按交易日分组计算集中度：成交额前 TOP_PCT 的个股合计 / 当日全市场成交额。

    停牌/无成交（amount<=0）不参与有成交家数统计，也不影响占比（0 位于
    排序尾部，既不会进入 top-k 也不贡献分子/分母）。
    """
    amounts = g["amount"]
    valid = amounts[amounts > 0]
    traded = len(valid)
    if traded < 10 or valid.sum() <= 0:
        return pd.Series({"conc": np.nan, "k": 0, "traded": traded, "total": 0.0})
    k = max(1, int(np.ceil(TOP_PCT * traded)))
    conc = valid.nlargest(k).sum() / valid.sum()
    return pd.Series({"conc": conc, "k": k, "traded": traded, "total": valid.sum()})


res = long_df.groupby("trade_date").apply(calc_conc)
res = res.dropna(subset=["conc"]).sort_index().tail(TREND_WINDOW)

# =====================================================================
# 4. 输出
# =====================================================================
if res.empty:
    print("无有效数据")
    sys.exit(1)

latest_d = res.index[-1]
latest = res.iloc[-1]
print(f"最新交易日 {latest_d} 市场集中度（成交额前{TOP_PCT:.0%}占比）: {latest['conc']:.2%}"
      f"  | 头部 {int(latest['k'])} 家 / 有成交 {int(latest['traded'])} 家"
      f"  | 全市场成交额 {latest['total'] / 1e8:.0f} 亿\n")

trend_rows = []
prev = None
for d, row in res.iterrows():
    chg = f"{row['conc'] - prev:+.2%}" if prev is not None else "-"
    flag = " ◀ 最新" if d == latest_d else ""
    trend_rows.append((d, f"{row['conc']:>7.2%}", f"{chg:>7}",
                       f"{row['total'] / 1e8:>9.0f}", f"{int(row['k']):>5d}",
                       f"{int(row['traded']):>5d}", flag))
    prev = row['conc']

print_table(("日期", "集中度", "较前日", "全市场成交(亿)", "头部家数", "有成交家数", "标记"), trend_rows)

print(f"\n运行时长: {time.time() - t_start:.2f}s")