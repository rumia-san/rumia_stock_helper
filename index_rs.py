# -*- coding: utf-8 -*-
"""index_rs.py — 指数动量选池（基于免费版 TickFlow）

将 stock_rs_etf.py 的动量策略（四因子 + 破位/超买/高波警示 + 两表输出）
应用到指数池 CN_Index（600+ 只），供人工挑选相对强势、风险可控的指数。

算子（与 stock_rs_etf.py 完全一致，指数不做规模中性化）：
  F1 相对强度 RS120 = ln(C/C_120) - ln(I/I_120)，相对中证全指(000985.SH)
  F2 加速度 ACC    = RS60(t) - RS60(t-60)
  F3 低波动        = -年化波动率(近60日)
  F4 距高点回撤    = 1 - C/max(C, 近60日最高收盘价)

合成与归一：各因子横截面 robust_z 后按权重加权
  score = 0.40*z(RS) + 0.25*z(ACC) + 0.20*z(lowvol) + 0.15*z(dd)

警示（不剔除）：
  - ⚠️高波：年化波动处横截面第90分位以上
  - ↘破位：距高回撤>20% 且 近10日<-3%
  - ↗超买：布林 %B 越过上轨（偏离2σ）

输出：按主题去重后两张表（表一全部 / 表二剔除高波），各取前 TOP_N。

运行方式：
    python index_rs.py
"""

import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import (with_rate_retry, robust_z, extract_index_theme,
                    is_index_bond, INDEX_EXCLUDE_SYMBOLS,
                    momentum_factors, bollinger_pct_b)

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
MIN_BARS = RS_WIN + 5   # 有效样本最少 K 线根数（次新指数/长期停更跳过）
VOL_WARN_PCT = 90   # 高波动警示的横截面分位
CHUNK = 2000         # 批量拉取时每次的数量

BENCHMARK = "000985.SH"  # 基准指数：中证全指

# =====================================================================
# 1. 数据获取
# =====================================================================
t_start = time.time()

with TickFlow.free() as tf:
    # ---- 1.1 指数池 ----
    data = tf.universes.get("CN_Index")
    all_symbols = data["symbols"]
    print(f"① 获取指数池共 {len(all_symbols)} 只")

    # ---- 1.2 批量拉取日 K 线（分批 + 限流重试） ----
    dfs = {}
    for i in range(0, len(all_symbols), CHUNK):
        chunk = all_symbols[i:i + CHUNK]
        part = with_rate_retry(tf.klines.batch, chunk,
                               period="1d", count=N_DAYS, as_dataframe=True)
        dfs.update(part)
        print(f"    已拉取 {min(i + CHUNK, len(all_symbols))}/{len(all_symbols)} ...")
    print(f"② 日 K 线拉取完成，返回 {len(dfs)} 只")

    # ---- 1.3 基准指数：中证全指 K 线 ----
    bm = with_rate_retry(tf.klines.get, BENCHMARK,
                         period="1d", count=N_DAYS, as_dataframe=True)
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    bm_close = bm["close"].astype(float)
    bm_ret = np.log(bm_close / bm_close.shift(1)).dropna()
    bm_ret.index = bm["trade_date"].iloc[1:]  # 以 trade_date 为索引，便于对齐
    print(f"③ 基准中证全指({BENCHMARK}) K 线 {len(bm)} 根")

# =====================================================================
# 2. 逐只计算因子
# =====================================================================
results = []   # 每个元素: (名称, 代码, rs120, acc, vol_annual, dd60, ret10, pct_b)
for sym in all_symbols:
    df = dfs.get(sym)
    if df is None or len(df) < MIN_BARS:
        continue  # 次新指数 / 长期停更：历史不足，跳过

    df = df.sort_values("trade_date").reset_index(drop=True)
    factors = momentum_factors(df, bm_ret, RS_WIN, ACC_WIN, VOL_WIN, DD_WIN)
    if factors is None:
        continue  # 与基准对齐后历史仍不足

    rs120, acc, vol_annual, dd60, ret10 = factors

    name = df.iloc[-1].get("name", sym)

    # ---- 指定名单排除 ----
    if sym in INDEX_EXCLUDE_SYMBOLS:
        continue

    # ---- 过滤债券类指数 ----
    if is_index_bond(name):
        continue

    # ---- 超买判据：布林 %B ----
    pct_b = bollinger_pct_b(df["close"].astype(float), BB_WIN, BB_STD)

    if not (np.isfinite(rs120) and np.isfinite(acc) and np.isfinite(vol_annual)
            and np.isfinite(dd60) and np.isfinite(ret10) and np.isfinite(pct_b)):
        continue

    results.append((name, sym, rs120, acc, vol_annual, dd60, ret10, pct_b))

print(f"\n④ 有效样本（历史充足且非债类/非名单排除）: {len(results)} 只")

# =====================================================================
# 3. 横截面处理：robust_z 归一 + 加权（不做规模中性化）
# =====================================================================
rs_vals = np.array([r[2] for r in results])
acc_vals = np.array([r[3] for r in results])
vol_vals = np.array([r[4] for r in results])
dd_vals = np.array([r[5] for r in results])
ret10_vals = np.array([r[6] for r in results])
bb_vals = np.array([r[7] for r in results])

lowvol_vals = -vol_vals  # 低波动因子 = 负的年化波动率

z_rs = robust_z(rs_vals)
z_acc = robust_z(acc_vals)
z_low = robust_z(lowvol_vals)
z_dd = robust_z(-dd_vals)  # 距高点回撤越深越低分

# 加权合成总分
scores = z_rs * W_RS + z_acc * W_ACC + z_low * W_LOWVOL + z_dd * W_DD

# 高波动警示阈值：横截面第 VOL_WARN_PCT 分位的年化波动率
vol_thr = np.nanpercentile(vol_vals, VOL_WARN_PCT)

# 按总分降序排序
scored = list(zip(results, scores))
scored.sort(key=lambda x: x[1], reverse=True)

# =====================================================================
# 4. 按主题去重 + 输出前 TOP_N
# =====================================================================
seen = set()
diverse = []
for (name, sym, rs120, acc, vol_annual, dd60, ret10, pct_b), sc in scored:
    theme = extract_index_theme(name)
    if theme in seen:
        continue
    seen.add(theme)
    diverse.append(((name, sym, rs120, acc, vol_annual, dd60, ret10, pct_b), sc))


def build_rows(entries, vol_thr):
    rows = []
    for (name, sym, rs120, acc, vol_annual, dd60, ret10, pct_b), sc in entries:
        theme = extract_index_theme(name)
        flags = []
        # 高波动警示：年化波动率处于横截面最高档（不剔除，仅提示）
        if vol_annual >= vol_thr:
            flags.append("⚠️高波")
        # 破位判据：距高回撤超阈值且近10日大跌
        if dd60 > DD_WARN and ret10 < RET10_WARN:
            flags.append("↘破位")
        # 超买判据：布林 %B 越过上轨（偏离>2σ，极端拉伸）
        if pct_b > OB_WARN_B:
            flags.append("↗超买")
        flag = "/".join(flags)
        rows.append((name[:16], sym, theme[:12],
                     f"{rs120:>7.1%}", f"{acc:>7.1%}",
                     f"{vol_annual:>7.1%}", f"{dd60:>7.1%}",
                     f"{sc:>6.2f}", flag))
    return rows


HEADERS = ("名称", "代码", "主题", "RS120", "加速度", "年化波动", "距高60", "总分", "提示")

print(f"波动率警示阈值: {vol_thr:.1%}（横截面第{VOL_WARN_PCT}分位）")
# 临时诊断：%B 分布，用于校准 OB_WARN_B 阈值
print("—— %B 分布（临时诊断，用于校准 OB_WARN_B）——")
for q in (80, 85, 90, 95, 99):
    print(f"  %B P{q} = {np.nanpercentile(bb_vals, q):.2f}")
print(f"  OB_WARN_B={OB_WARN_B} 时触发 {int((bb_vals > OB_WARN_B).sum())}/{len(bb_vals)} 只\n")

print(f"--- 表一：主题去重后总分前 {min(TOP_N, len(diverse))} ---")
print_table(HEADERS, build_rows(diverse[:TOP_N], vol_thr))

# 表二：剔除高波动警示者（保留回撤安全），语义与股票/ETF版一致（表二 ⊆ 表一）
safe = [e for e in diverse if e[0][4] < vol_thr]
print(f"\n--- 表二：剔除高波后总分前 {min(TOP_N, len(safe))} ---")
print_table(HEADERS, build_rows(safe[:TOP_N], vol_thr))

print(f"\n运行时长: {time.time() - t_start:.2f}s")
