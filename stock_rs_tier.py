# -*- coding: utf-8 -*-
"""
stock_rs_tier.py — 全 A 股动量梯队选股（动量分前 10%~20% 梯队）

=====================================================================
一、策略概述
=====================================================================
以「沪深京全部 A 股」为股票池（CN_Equity_A，约 5500+ 只），用三个
正交算子打分（**不含低波动/高波因子**），输出动量分排名第 10%~20%
梯队的候选股，供人工二次挑选。

算子（均做市值中性化）：
  F1 相对强度 RS120（趋势"水位"）
      RS120 = ln(C_t / C_{t-120}) - ln(I_t / I_{t-120})，
      即个股相对中证全指(000985.SH)的 120 日对数累计超额收益。

  F2 加速度 ACC（趋势"斜率/拐点"）
      ACC = RS60(t) - RS60(t-60)，>0 加速、<0 衰减。

  F3 距高点回撤惩罚（拦截"已调头/超回调"）
      dd60 = 1 - C_t / max(近60日最高收盘价)，回撤越大分越低。

不设低波动因子：本脚本专注纯动量，不把波动率纳入评分、也不做
「⚠️高波」剔除（年化波动仅保留在表中作参考）。

市值中性化：
  三个因子各自对 ln(总市值) 做横截面一元线性回归，取残差剥离
  "小市值"风格的干扰。

合成与归一：
  各因子先 robust_z 归一（中位数/MAD），再按权重加权：
      score = 0.50*z(RS残差) + 0.30*z(ACC残差) + 0.20*z(dd残差)

破位判据（警示用，不硬剔除）：
  dd60 > 20% 且 近10日收益 < -3% 时以「↘破位」标注。

连板软惩罚（抑制连板妖股）：
  前 LB_GRACE(3) 板免费，之后每多一板罚 LB_PEN 分，从有效总分扣除；
  lb >= LB_WARN(4) 时以「🔥连板」标注，不硬剔除。

输出：
  按有效总分降序排名，输出**第 10%~20% 梯队**（TIER_LO~TIER_HI），
  即动量分排名处于前 10% 之外、前 20% 之内的候选，附名次与警示。

=====================================================================
二、数据源说明（免费版限制）
=====================================================================
- 免费版可获取：历史日 K 线、标的信息（含总股本 total_shares）、
  标的池列表。
- 免费版不可用：实时行情、分钟级 K 线、财务数据。
- 因此总市值用「最新收盘价 × total_shares」近似计算。
- 免费版限速 60 次/分钟，本脚本对批量调用做了限流自动重试。

=====================================================================
三、运行方式
=====================================================================
    python stock_rs_tier.py
=====================================================================
"""

import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import (with_rate_retry, robust_z, neutralize, board_limit,
                    get_name, momentum_factors, count_limit_boards)

# =====================================================================
# 可调参数区
# =====================================================================
# 三个正交因子的权重（和为 1；不含低波动因子）
W_RS = 0.50     # F1 相对强度权重
W_ACC = 0.30    # F2 加速度权重
W_DD = 0.20     # F3 距高点回撤惩罚权重（回撤越大分越低）

TIER_LO = 0.10   # 梯队下界：动量分排名前 10% 之外
TIER_HI = 0.20   # 梯队上界：动量分排名前 20% 以内（含）
TOP_N = 30       # 从梯队中取前多少名输出
N_DAYS = 260        # 每只拉取的日 K 根数；越长越稳，最少需 >=125 根
RS_WIN = 120        # F1 相对强度的回溯窗口（交易日）
ACC_WIN = 60        # F2 加速度的回溯窗口（交易日）
VOL_WIN = 60        # 年化波动率的计算窗口（交易日，仅展示）
DD_WIN = 60         # F3 距高点回撤的回溯窗口（交易日）
DD_WARN = 0.20      # 破位判据：距近 DD_WIN 日高点回撤阈值
RET10_WARN = -0.03  # 破位判据：近10日收益阈值
LB_GRACE = 3        # 连板"免费"天数：≤此连板数不惩罚（上涨初期/真强势）
LB_PEN = 0.15       # 每超出 1 板的软罚分
LB_WARN = 4         # 连板警示：≥此天数打「🔥连板」标（连板妖股特征）
MIN_BARS = RS_WIN + 5   # 有效样本最少 K 线根数（不足视为次新股/停牌，跳过）
ST_EXCLUDE = True   # 是否剔除名称含 ST 的股票（ST 动量信号失真且退市风险高）
CHUNK = 2000         # 批量拉取时每次的股票数量（分批降低单次响应压力）

BENCHMARK = "000985.SH"  # 基准指数：中证全指

# =====================================================================
# 1. 数据获取
# =====================================================================
t_start = time.time()

with TickFlow.free() as tf:
    # ---- 1.1 全 A 股池 ----
    data = tf.universes.get("CN_Equity_A")
    all_symbols = data["symbols"]
    print(f"① 获取全 A 股池共 {len(all_symbols)} 只")

    # ---- 1.2 拉取总股本（用于估算总市值） ----
    insts = with_rate_retry(tf.instruments.batch, all_symbols)
    total_shares = {}
    for inst in insts:
        total_shares[inst["symbol"]] = inst.get("ext", {}).get("total_shares") or 0
    print(f"② 拉取标的信息完成，含总股本的标的 {len(total_shares)} 只")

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
# 2. 逐股计算因子
# =====================================================================
results = []   # 每个元素: (名称, 代码, rs120, acc, vol_annual, mcap, dd60, ret10, lb)
for sym in all_symbols:
    df = dfs.get(sym)
    if df is None or len(df) < MIN_BARS:
        continue  # 次新股 / 长期停牌：历史不足，跳过

    df = df.sort_values("trade_date").reset_index(drop=True)
    factors = momentum_factors(df, bm_ret, RS_WIN, ACC_WIN, VOL_WIN, DD_WIN)
    if factors is None:
        continue  # 与基准对齐后历史仍不足

    rs120, acc, vol_annual, dd60, ret10 = factors

    name = get_name(df, sym)

    # ---- ST 过滤 ----
    if ST_EXCLUDE and "ST" in name.upper():
        continue

    # ---- 连续涨停天数 lb（连板妖股判据） ----
    # 从最新日往回数连续收涨停的天数；涨停按对应板块的涨跌停幅度 ±1% 容差判定。
    limit = board_limit(name, sym)
    lb = count_limit_boards(df["close"].astype(float), limit)

    if not (np.isfinite(rs120) and np.isfinite(acc) and np.isfinite(vol_annual)
            and np.isfinite(dd60) and np.isfinite(ret10)):
        continue

    # ---- 总市值 = 最新收盘价 × 总股本 ----
    mcap = total_shares.get(sym, 0) * df["close"].astype(float).iloc[-1]
    if mcap <= 0:
        continue

    results.append((name, sym, rs120, acc, vol_annual, mcap, dd60, ret10, lb))

print(f"\n⑤ 有效样本（历史充足且非ST）: {len(results)} 只")

# =====================================================================
# 3. 横截面处理：市值中性化 + robust_z 归一 + 加权
# =====================================================================
rs_vals = np.array([r[2] for r in results])
acc_vals = np.array([r[3] for r in results])
mcap_vals = np.array([r[5] for r in results])
dd_vals = np.array([r[6] for r in results])
ret10_vals = np.array([r[7] for r in results])
lb_vals = np.array([r[8] for r in results])

# 市值取对数，作为中性化回归的自变量（0/缺失置 NaN）
ln_mcap = np.log(np.where(mcap_vals > 0, mcap_vals, np.nan))
dd_neg = -dd_vals  # 回撤因子 = 负的回撤幅度（回撤越大越差）

# 三个因子分别对 ln(市值) 回归取残差 → 市值中性化
rs_neu = neutralize(rs_vals, ln_mcap)
acc_neu = neutralize(acc_vals, ln_mcap)
dd_neu = neutralize(dd_neg, ln_mcap)

# robust_z 归一，使各因子量纲一致、可加权
z_rs = robust_z(rs_neu)
z_acc = robust_z(acc_neu)
z_dd = robust_z(dd_neu)

# 加权合成总分（纯动量：RS/加速度/回撤，不含低波）
scores = z_rs * W_RS + z_acc * W_ACC + z_dd * W_DD

# 破位判据：距高点回撤超阈值 且 近10日仍在下跌（已调头/超回调）
break_mask = (dd_vals > DD_WARN) & (ret10_vals < RET10_WARN)

# 连板软惩罚：前 LB_GRACE 板免费，之后每多一板罚分（不硬剔除）
eff_scores = scores - LB_PEN * np.maximum(0, lb_vals - LB_GRACE)

# 按有效总分降序排序（sc 展示的是罚分后的有效总分，排序与展示一致）
scored = list(zip(results, eff_scores, rs_neu, acc_neu, dd_neu, break_mask))
scored.sort(key=lambda x: x[1], reverse=True)

# =====================================================================
# 4. 输出第 10%~20% 动量梯队
# =====================================================================

def build_rows(entries, start):
    """把排序后的条目列表格式化为表格行（名次为全池排名）。"""
    rows = []
    for idx, ((name, sym, rs120, acc, vol_annual, mcap, dd60, ret10, lb),
              sc, rs_n, acc_n, dd_n, is_break) in enumerate(entries, start=start):
        flags = []
        # 破位警示：距近60日高点回撤超阈值 且 近10日仍在下跌（已调头/超回调）
        if is_break:
            flags.append("↘破位")
        # 连板妖股警示：连板天数达到阈值
        if lb >= LB_WARN:
            flags.append("🔥连板")
        flag = "/".join(flags)
        rows.append((f"{idx:>5d}", name[:8], sym,
                     f"{rs120:>7.1%}", f"{acc:>7.1%}",
                     f"{vol_annual:>7.1%}", f"{dd60:>7.1%}",
                     f"{lb:>3d}",
                     f"{mcap / 1e8:>8.0f}", f"{sc:>6.2f}", flag))
    return rows


HEADERS = ("名次", "名称", "代码", "RS120", "加速度", "年化波动", "距高60", "连板", "市值(亿)", "总分", "提示")

n = len(scored)
lo = int(n * TIER_LO)
hi = int(n * TIER_HI)
tier = scored[lo:hi][:TOP_N]

print(f"\n动量梯队：总样本 {n} 只，第 {TIER_LO:.0%}~{TIER_HI:.0%} 梯队 = 名次 {lo + 1}~{hi}，共 {len(scored[lo:hi])} 只，取其中前 {len(tier)} 名")
print(f"（注：不设低波动因子，⚠️高波 不再剔除；年化波动仅作参考）\n")

print_table(HEADERS, build_rows(tier, lo + 1))

print(f"\n运行时长: {time.time() - t_start:.2f}s")
