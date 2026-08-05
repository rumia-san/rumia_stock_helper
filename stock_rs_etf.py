# -*- coding: utf-8 -*-
"""
stock_rs_etf.py — 沪深 ETF 动量选池（基于免费版 TickFlow）

=====================================================================
一、策略概述
=====================================================================
以「沪深 ETF」为股票池（CN_ETF，1500+ 只），沿用与股票版相同的
四个正交算子打分，选出相对强势、风险可控的 ETF 候选，供人工挑选。

算子（与 stock_rs.py / stock_rs_full.py 一致）：
  F1 相对强度 RS120（趋势"水位"）
      RS120 = ln(C_t / C_{t-120}) - ln(I_t / I_{t-120})
      C_t = ETF 当日净值/收盘价；I_t = 中证全指(000985.SH)收盘价。
      即 ETF 相对大盘的 120 日对数累计超额收益，剔除系统性 β。

  F2 加速度 ACC（趋势"斜率/拐点"）
      ACC = RS60(t) - RS60(t-60)
          = Σ(近60日超额对数收益) - Σ(60日之前的60日超额对数收益)
      >0 动量加速，<0 动量衰减。

  F3 低波动（风格/防御）
      lowvol = -σ_annual，σ_annual = 近60日日收益标准差 × √252。

  F4 距高点回撤（风险控制）
      dd60 = 1 - C_t / max(C_{t-60..t-1})，距近60日高点回撤越深越扣分。
      另结合近10日收益判破位：dd60>20% 且 近10日<-3% → ↘破位警示。

不做规模中性化：
  股票版需要市值中性化，是因为市值本身是一个横截面"风格因子"
  （小盘 vs 大盘与收益系统性相关）。但 ETF 不同：
  - 不同 ETF 的规模（份额×净值）本来就由产品结构与募集渠道决定，
    不是一种可定价的风格维度；
  - 波动率反映的是其底层标的（指数）的波动，而非 ETF 自身属性。
  因此对 ETF 按规模中性化会错误地压低/抬高某类产品，故本脚本
  **不做规模中性化**。基金规模仅保留在输出表中作流动性参考。

合成与归一：
  各因子横截面 robust_z 归一后按权重加权：
      score = 0.40*z(RS) + 0.25*z(ACC) + 0.20*z(lowvol) + 0.15*z(dd)

输出：
  过滤债类/货币类 ETF，按主题去重后输出两张表：
  - 表一：总分前 TOP_N
  - 表二：剔除年化波动处横截面第90分位以上的「⚠️高波」后，总分前 TOP_N
  距高回撤超阈值且近10日大跌者追加「↘破位」警示（不剔除）。

=====================================================================
二、数据源说明（免费版限制）
=====================================================================
- 免费版可获取：历史日 K 线、标的信息（含 total_shares 基金份额）、
  标的池列表。
- 免费版不可用：实时行情、分钟级 K 线、财务数据。
- 基金规模（份额 × 最新净值）仅用于输出表展示，不参与评分。
- 免费版限速 60 次/分钟，批量调用带限流自动重试。

=====================================================================
三、运行方式
=====================================================================
    python stock_rs_etf.py
=====================================================================
"""

import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import with_rate_retry, robust_z, extract_theme, is_bond_or_money, get_name

# =====================================================================
# 可调参数区
# =====================================================================
W_RS = 0.40     # F1 相对强度权重
W_ACC = 0.25    # F2 加速度权重
W_LOWVOL = 0.20 # F3 低波动权重
W_DD = 0.15     # F4 距高点回撤权重

TOP_N = 50          # 输出候选只数（供人工挑选）
N_DAYS = 260        # 每只拉取的日 K 根数；最少需 >=125 根
RS_WIN = 120        # F1 相对强度的回溯窗口（交易日）
ACC_WIN = 60        # F2 加速度的回溯窗口（交易日）
VOL_WIN = 60        # F3 波动率的计算窗口（交易日）
DD_WIN = 60         # F4 距高点回撤的回溯窗口（交易日）
DD_WARN = 0.20      # 距高回撤预警阈值（破位判据用）
RET10_WARN = -0.03  # 近10日收益预警阈值（破位判据用）
BB_WIN = 20         # 布林带窗口（超买警示用）
BB_STD = 2          # 布林带宽σ倍数
OB_WARN_B = 1.0     # 超买警示：%B 超过该值触发（默认=越过2σ上轨，待校准）
MIN_BARS = RS_WIN + 5   # 有效样本最少 K 线根数（次新 ETF/停牌跳过）
VOL_WARN_PCT = 90   # 高波动警示的横截面分位
CASH_VOL_THRESHOLD = 0.01  # 年化波动低于此阈值的货币/现金类产品，剔除
CHUNK = 2000         # 批量拉取时每次的数量（分批降低单次响应压力）

BENCHMARK = "000985.SH"  # 基准指数：中证全指

# =====================================================================
# 1. 数据获取
# =====================================================================
t_start = time.time()

with TickFlow.free() as tf:
    # ---- 1.1 ETF 池 ----
    data = tf.universes.get("CN_ETF")
    all_symbols = data["symbols"]
    print(f"① 获取沪深 ETF 池共 {len(all_symbols)} 只")

    # ---- 1.2 拉取基金份额（仅用于输出表展示规模列，不参与评分） ----
    insts = with_rate_retry(tf.instruments.batch, all_symbols)
    total_shares = {}
    for inst in insts:
        total_shares[inst["symbol"]] = inst.get("ext", {}).get("total_shares") or 0
    print(f"② 拉取标的信息完成，含份额的标的 {len(total_shares)} 只")

    # ---- 1.3 批量拉取日 K 线（分批 + 限流重试） ----
    dfs = {}
    for i in range(0, len(all_symbols), CHUNK):
        chunk = all_symbols[i:i + CHUNK]
        part = with_rate_retry(tf.klines.batch, chunk,
                               period="1d", count=N_DAYS, as_dataframe=True)
        dfs.update(part)
        print(f"    已拉取 {min(i + CHUNK, len(all_symbols))}/{len(all_symbols)} ...")
    print(f"③ 日 K 线拉取完成，返回 {len(dfs)} 只")

    # ---- 1.4 基准指数：中证全指 K 线 ----
    bm = with_rate_retry(tf.klines.get, BENCHMARK,
                         period="1d", count=N_DAYS, as_dataframe=True)
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    bm_close = bm["close"].astype(float)
    bm_ret = np.log(bm_close / bm_close.shift(1)).dropna()
    bm_ret.index = bm["trade_date"].iloc[1:]  # 以 trade_date 为索引，便于对齐
    print(f"④ 基准中证全指({BENCHMARK}) K 线 {len(bm)} 根")

# =====================================================================
# 2. 逐只计算因子
# =====================================================================
results = []   # 每个元素: (名称, 代码, rs120, acc, vol_annual, fund_size)
for sym in all_symbols:
    df = dfs.get(sym)
    if df is None or len(df) < MIN_BARS:
        continue  # 次新 ETF / 长期停牌：历史不足，跳过

    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)

    # ---- 对数日收益序列，索引设为 trade_date ----
    ret = np.log(close / close.shift(1))
    ret.index = df["trade_date"]

    # ---- 相对大盘的日超额对数收益（按交易日对齐） ----
    excess = (ret - bm_ret.reindex(ret.index)).dropna()
    if len(excess) < RS_WIN:
        continue

    name = get_name(df, sym)

    # ---- 过滤债类 / 货币类 ETF ----
    if is_bond_or_money(name):
        continue

    # ---- F1 相对强度 RS120 ----
    rs120 = excess.iloc[-RS_WIN:].sum()

    # ---- F2 加速度 ACC = RS60(t) - RS60(t-60) ----
    rs_now = excess.iloc[-ACC_WIN:].sum()
    rs_prev = excess.iloc[-RS_WIN:-ACC_WIN].sum()
    acc = rs_now - rs_prev

    # ---- F3 年化波动率 ----
    vol_daily = ret.iloc[-VOL_WIN:].std()
    vol_annual = vol_daily * np.sqrt(252) if np.isfinite(vol_daily) else np.nan

    # ---- F4 距高点回撤 dd60 + 近10日收益 ret10 ----
    # dd60 = 1 - 最新价 / 近60日最高收盘价（含当日）；ret10 = 近10日涨跌幅。
    if len(close) < 2:
        continue
    win_high = close.iloc[-DD_WIN - 1:-1].max()  # 不含当日，避免当日破位误报
    dd60 = 1 - close.iloc[-1] / win_high if win_high > 0 else np.nan
    ret10 = close.iloc[-1] / close.iloc[-11] - 1

    # ---- 超买判据：布林 %B（超买警示用） ----
    # %B = (C - 下轨)/(上轨 - 下轨)，跨越上轨(>1)即偏离2σ，属极端拉伸。
    bb_ma = close.rolling(BB_WIN).mean().iloc[-1]
    bb_std = close.rolling(BB_WIN).std().iloc[-1]
    upper = bb_ma + BB_STD * bb_std
    lower = bb_ma - BB_STD * bb_std
    pct_b = (close.iloc[-1] - lower) / (upper - lower) if (upper - lower) > 0 else np.nan

    if not (np.isfinite(rs120) and np.isfinite(acc) and np.isfinite(vol_annual)
            and np.isfinite(dd60) and np.isfinite(ret10) and np.isfinite(pct_b)):
        continue

    # 剔除货币/现金类产品（如华宝添益、快钱、日日鑫等）：价格几乎不动，
    # 年化波动趋近 0。它们没有动量意义，且会因"低波动因子"虚高评分。
    # 用波动阈值判定比逐个名称匹配更稳健（不依赖命名规律）。
    if vol_annual < CASH_VOL_THRESHOLD:
        continue

    # ---- 基金规模 = 最新净值 × 总份额（仅展示用） ----
    fund_size = total_shares.get(sym, 0) * close.iloc[-1]

    results.append((name, sym, rs120, acc, vol_annual, fund_size, dd60, ret10, pct_b))

print(f"\n⑤ 有效样本（历史充足且非债/货币/现金类）: {len(results)} 只")

# =====================================================================
# 3. 横截面处理：robust_z 归一 + 加权（不做规模中性化）
# =====================================================================
rs_vals = np.array([r[2] for r in results])
acc_vals = np.array([r[3] for r in results])
vol_vals = np.array([r[4] for r in results])
size_vals = np.array([r[5] for r in results])  # 仅供展示，不参与评分
dd_vals = np.array([r[6] for r in results])

lowvol_vals = -vol_vals  # 低波动因子 = 负的年化波动率

# 各因子横截面 robust_z 归一，量纲一致后可加权（ETF 不做规模中性化）
z_rs = robust_z(rs_vals)
z_acc = robust_z(acc_vals)
z_low = robust_z(lowvol_vals)
z_dd = robust_z(-dd_vals)  # 距高点回撤越深越低分

# 加权合成总分
scores = z_rs * W_RS + z_acc * W_ACC + z_low * W_LOWVOL + z_dd * W_DD

# 高波动警示阈值：横截面第 VOL_WARN_PCT 分位的年化波动率
vol_thr = np.nanpercentile(vol_vals, VOL_WARN_PCT)

# 按总分降序排序（附带 z_rs / z_low 用于输出背离提示）
scored = list(zip(results, scores))
scored.sort(key=lambda x: x[1], reverse=True)

# =====================================================================
# 4. 按主题去重 + 输出前 TOP_N
# =====================================================================
# 同一投资主题只保留得分最高的一只，避免候选扎堆同一板块。
seen = set()
diverse = []
for (name, sym, rs120, acc, vol_annual, fund_size, dd60, ret10, pct_b), sc in scored:
    theme = extract_theme(name)
    if theme in seen:
        continue
    seen.add(theme)
    diverse.append(((name, sym, rs120, acc, vol_annual, fund_size, dd60, ret10, pct_b), sc))


def build_rows(entries, vol_thr):
    rows = []
    for (name, sym, rs120, acc, vol_annual, fund_size, dd60, ret10, pct_b), sc in entries:
        theme = extract_theme(name)
        flags = []
        # 高波动警示：年化波动率处于横截面最高档（不剔除，仅提示）
        if vol_annual >= vol_thr:
            flags.append("⚠️高波")
        # 破位判据：距高回撤超阈值且近10日大跌（与股票版一致）
        if dd60 > DD_WARN and ret10 < RET10_WARN:
            flags.append("↘破位")
        # 超买判据：布林 %B 越过上轨（偏离>2σ，极端拉伸，警示不剔除）
        if pct_b > OB_WARN_B:
            flags.append("↗超买")
        flag = "/".join(flags)
        rows.append((name[:14], sym, theme[:12],
                     f"{rs120:>7.1%}", f"{acc:>7.1%}",
                     f"{vol_annual:>7.1%}", f"{dd60:>7.1%}",
                     f"{fund_size / 1e8:>7.1f}",
                     f"{sc:>6.2f}", flag))
    return rows

print(f"波动率警示阈值: {vol_thr:.1%}（横截面第{VOL_WARN_PCT}分位）\n")

print("表一 · 主题去重后总分前 %d（仅供参考，不分主次）" % TOP_N)
print_table(("名称", "代码", "主题", "RS120", "加速度", "年化波动", "距高60", "规模(亿)", "总分", "提示"),
            build_rows(diverse[:TOP_N], vol_thr))

# 表二：剔除高波动警示者（保留回撤安全），与股票版语义一致（表二 ⊆ 表一）
safe = [e for e in diverse if e[0][4] < vol_thr]
print("表二 · 剔除高波后总分前 %d" % TOP_N)
print_table(("名称", "代码", "主题", "RS120", "加速度", "年化波动", "距高60", "规模(亿)", "总分", "提示"),
            build_rows(safe[:TOP_N], vol_thr))

print(f"\n运行时长: {time.time() - t_start:.2f}s")
