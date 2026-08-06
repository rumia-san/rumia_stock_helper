# -*- coding: utf-8 -*-
"""index_rs_short.py — 指数短线动量选池（基于免费版 TickFlow）

将 index_rs.py 的长周期动量骨架套用短周期因子，找出"短线动量好"的指数：
近期涨幅大、短期相对大盘强势且加速、贴近近20日高点（突破形态）。

算子（全部短线窗口，指数不做规模中性化）：
  F1 近10日涨幅 R10   = C_t/C_{t-10} - 1
  F2 短相对强度 RS20  = Σ(近20日超额对数收益) vs 中证全指(000985.SH)
  F3 短加速度 ACC10   = Σ(近10日超额) - Σ(前10日超额)
  F4 贴近20日高点     = -(dd20)，dd20 = 1 - C_t/max(近20日最高收盘)
     越贴近近期高点分越高（捕捉突破），与长版的"罚深回撤"相反。

合成与归一：各因子横截面 robust_z 后按权重加权
  score = 0.35*z(R10) + 0.25*z(RS20) + 0.20*z(ACC10) + 0.20*z(-dd20)
不把低波放进评分（短线动量标的波动天然高），仅保留 ⚠️高波 作警示。

警示（不剔除）：
  - ⚠️高波：年化波动处横截面第90分位以上
  - ↘破位：dd20>15% 且 近5日<-3%（短周期破位，阈值比长版更紧）
  - ↗超买：布林 %B 越过上轨（偏离2σ）

输出：按主题去重后两张表（表一全部 / 表二剔除高波），各取前 TOP_N。

运行方式：
    python index_rs_short.py
"""

import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import (with_rate_retry, robust_z, extract_index_theme,
                    is_index_bond, INDEX_EXCLUDE_SYMBOLS,
                    excess_log_ret, bollinger_pct_b)

# =====================================================================
# 可调参数区
# =====================================================================
W_R10 = 0.35     # F1 近10日涨幅权重
W_RS20 = 0.25    # F2 短相对强度权重
W_ACC10 = 0.20   # F3 短加速度权重
W_DD20 = 0.20    # F4 贴近20日高点权重

TOP_N = 30          # 输出候选只数（供人工挑选）
N_DAYS = 260        # 每只拉取的日 K 根数；短窗口策略只需几十根，多拉更稳
R10_WIN = 10        # F1 近10日涨幅窗口
RS20_WIN = 20       # F2 短相对强度窗口
ACC10_WIN = 10      # F3 短加速度窗口
DD20_WIN = 20       # F4 距20日高点回撤窗口
VOL_WIN = 60        # 年化波动率计算窗口（仅警示用）
DD20_WARN = 0.15    # 破位判据：距近20日高点回撤阈值（短版更紧）
RET5_WARN = -0.03   # 破位判据：近5日收益阈值
BB_WIN = 20         # 布林带窗口（超买警示用）
BB_STD = 2          # 布林带宽σ倍数
OB_WARN_B = 1.0     # 超买警示：%B 超过该值触发（默认=越过2σ上轨，待校准）
MIN_BARS = 60       # 有效样本最少 K 线根数（不足跳过）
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
# 每个元素: (名称, 代码, r10, rs20, acc10, dd20, vol_annual, ret5, pct_b)
results = []
for sym in all_symbols:
    df = dfs.get(sym)
    if df is None or len(df) < MIN_BARS:
        continue  # 次新指数 / 长期停更：历史不足，跳过

    df = df.sort_values("trade_date").reset_index(drop=True)
    close, ret, excess = excess_log_ret(df, bm_ret)
    if len(excess) < RS20_WIN:
        continue

    name = df.iloc[-1].get("name", sym)

    # ---- 指定名单排除 ----
    if sym in INDEX_EXCLUDE_SYMBOLS:
        continue

    # ---- 过滤债券类指数 ----
    if is_index_bond(name):
        continue

    # ---- F1 近10日涨幅 ----
    r10 = close.iloc[-1] / close.iloc[-R10_WIN - 1] - 1

    # ---- F2 短相对强度 RS20 ----
    rs20 = excess.iloc[-RS20_WIN:].sum()

    # ---- F3 短加速度 ACC10 = 近10日超额 - 前10日超额 ----
    acc_now = excess.iloc[-ACC10_WIN:].sum()
    acc_prev = excess.iloc[-2 * ACC10_WIN:-ACC10_WIN].sum()
    acc10 = acc_now - acc_prev

    # ---- F4 距20日高点回撤 dd20（不含当日，用之前20日） ----
    peak20 = close.iloc[-DD20_WIN - 1:-1].max()
    dd20 = 1 - close.iloc[-1] / peak20 if peak20 > 0 else np.nan

    # ---- 近5日收益（短周期破位判据） ----
    ret5 = close.iloc[-1] / close.iloc[-6] - 1 if len(close) >= 6 else np.nan

    # ---- 年化波动率（仅警示用） ----
    vol_daily = ret.iloc[-VOL_WIN:].std()
    vol_annual = vol_daily * np.sqrt(252) if np.isfinite(vol_daily) else np.nan

    # ---- 超买判据：布林 %B ----
    pct_b = bollinger_pct_b(close, BB_WIN, BB_STD)

    if not (np.isfinite(r10) and np.isfinite(rs20) and np.isfinite(acc10)
            and np.isfinite(dd20) and np.isfinite(ret5)
            and np.isfinite(vol_annual) and np.isfinite(pct_b)):
        continue

    results.append((name, sym, r10, rs20, acc10, dd20, vol_annual, ret5, pct_b))

print(f"\n④ 有效样本（历史充足且非债类/非名单排除）: {len(results)} 只")

# =====================================================================
# 3. 横截面处理：robust_z 归一 + 加权（不做规模中性化）
# =====================================================================
r10_vals = np.array([r[2] for r in results])
rs20_vals = np.array([r[3] for r in results])
acc10_vals = np.array([r[4] for r in results])
dd20_vals = np.array([r[5] for r in results])
vol_vals = np.array([r[6] for r in results])
ret5_vals = np.array([r[7] for r in results])
bb_vals = np.array([r[8] for r in results])

z_r10 = robust_z(r10_vals)
z_rs20 = robust_z(rs20_vals)
z_acc10 = robust_z(acc10_vals)
z_dd20 = robust_z(-dd20_vals)  # 越贴近20日高点分越高

# 加权合成总分
scores = z_r10 * W_R10 + z_rs20 * W_RS20 + z_acc10 * W_ACC10 + z_dd20 * W_DD20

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
for (name, sym, r10, rs20, acc10, dd20, vol_annual, ret5, pct_b), sc in scored:
    theme = extract_index_theme(name)
    if theme in seen:
        continue
    seen.add(theme)
    diverse.append(((name, sym, r10, rs20, acc10, dd20, vol_annual, ret5, pct_b), sc))


def build_rows(entries, vol_thr):
    rows = []
    for (name, sym, r10, rs20, acc10, dd20, vol_annual, ret5, pct_b), sc in entries:
        theme = extract_index_theme(name)
        flags = []
        # 高波动警示：年化波动率处于横截面最高档（不剔除，仅提示）
        if vol_annual >= vol_thr:
            flags.append("⚠️高波")
        # 短周期破位：距20日高点回撤超阈值 且 近5日仍在下跌
        if dd20 > DD20_WARN and ret5 < RET5_WARN:
            flags.append("↘破位")
        # 超买判据：布林 %B 越过上轨（偏离>2σ，极端拉伸）
        if pct_b > OB_WARN_B:
            flags.append("↗超买")
        flag = "/".join(flags)
        rows.append((name[:16], sym, theme[:12],
                     f"{r10:>7.1%}", f"{rs20:>7.1%}", f"{acc10:>7.1%}",
                     f"{dd20:>7.1%}", f"{vol_annual:>7.1%}",
                     f"{sc:>6.2f}", flag))
    return rows


HEADERS = ("名称", "代码", "主题", "近10日", "RS20", "短加速", "距高20", "年化波动", "总分", "提示")

print(f"波动率警示阈值: {vol_thr:.1%}（横截面第{VOL_WARN_PCT}分位）")
# 临时诊断：%B 分布，用于校准 OB_WARN_B 阈值
print("—— %B 分布（临时诊断，用于校准 OB_WARN_B）——")
for q in (80, 85, 90, 95, 99):
    print(f"  %B P{q} = {np.nanpercentile(bb_vals, q):.2f}")
print(f"  OB_WARN_B={OB_WARN_B} 时触发 {int((bb_vals > OB_WARN_B).sum())}/{len(bb_vals)} 只\n")

print(f"--- 表一：主题去重后总分前 {min(TOP_N, len(diverse))} ---")
print_table(HEADERS, build_rows(diverse[:TOP_N], vol_thr))

# 表二：剔除高波动警示者（保留回撤安全），语义与股票/ETF版一致（表二 ⊆ 表一）
safe = [e for e in diverse if e[0][6] < vol_thr]
print(f"\n--- 表二：剔除高波后总分前 {min(TOP_N, len(safe))} ---")
print_table(HEADERS, build_rows(safe[:TOP_N], vol_thr))

print(f"\n运行时长: {time.time() - t_start:.2f}s")
