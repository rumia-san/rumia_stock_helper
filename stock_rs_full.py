# -*- coding: utf-8 -*-
"""
stock_rs_full.py — 全 A 股动量选股（基于免费版 TickFlow）

=====================================================================
一、策略概述
=====================================================================
以「沪深京全部 A 股」为股票池（CN_Equity_A，约 5500+ 只），用四个
正交算子打分，选出相对强势且风险可控的候选股，供人工二次挑选。

算子：
  F1 相对强度 RS120（趋势"水位"）
      RS120 = ln(C_t / C_{t-120}) - ln(I_t / I_{t-120})
      C_t = 个股当日收盘价；I_t = 中证全指(000985.SH)当日收盘价。
      即个股相对大盘的 120 日对数累计超额收益，剔除了系统性 β。

  F2 加速度 ACC（趋势"斜率/拐点"，一阶动量的一阶差分）
      ACC = RS60(t) - RS60(t-60)
          = Σ(近60日超额对数收益) - Σ(60日之前的60日超额对数收益)
      ACC > 0 表示动量在加速，< 0 表示动量在衰减/拐头。

  F3 低波动（风格/防御维度）
      lowvol = -σ_annual，σ_annual = 近60日日收益标准差 × √252。
      低波动因子为负值，取反后越高越好。

  F4 距高点回撤惩罚（拦截"已调头/超回调"）
      dd60 = 1 - C_t / max(C, 近60日最高收盘价)
      距近60日高点回撤越大，F4 越小（惩罚越重）。用于避免选出
      长期 RS 仍高、但已从高点掉头并超正常回调的股票。

市值中性化：
  对 F1/F2/F3/F4 四个因子各自对 ln(总市值) 做横截面一元线性回归，
  取残差作为中性化后的因子值，剥离"小市值"风格的干扰。

合成与归一：
  每个因子先横截面 robust_z 归一（中位数/MAD，抗极端值），
  再按权重加权：
      score = 0.40*z(RS残差) + 0.25*z(ACC残差)
            + 0.20*z(lowvol残差) + 0.15*z(dd残差)

破位判据（警示用，不硬剔除）：
  当 dd60 > 20% 且 近10日收益 < -3% 时，判定为"已调头/超回调"，
  在两个表中均以「↘破位」标注，供人工重点审。

连板软惩罚（抑制连板妖股）：
  对连续涨停天数 lb 做软惩罚：前 LB_GRACE(3) 板免费（保留上涨初期/
  真强势），之后每多一板罚 LB_PEN 分，从有效总分中扣除，把连板妖股
  排序后移；lb >= LB_WARN(4) 时以「🔥连板」标注警示，不硬剔除。

输出：
  输出两张表：
  - 表一：总分降序取前 TOP_N 只（全部候选）。对年化波动率处于
    横截面最高档(第90分位)的股票追加「⚠️高波」警示，但不剔除。
  - 表二：排除 ⚠️高波 标的后再取前 TOP_N 只，聚焦"相对强势且
    波动可控"的候选，供人工挑选。
  两表均含「距高60」「连板」列及「↘破位」「🔥连板」警示。

=====================================================================
二、数据源说明（免费版限制）
=====================================================================
- 免费版可获取：历史日 K 线、标的信息（含总股本 total_shares）、
  标的池列表。
- 免费版不可用：实时行情、分钟级 K 线、财务数据。
- 因此总市值用「最新收盘价 × total_shares」近似计算。
  注：若 close 为前复权价，除权日会被股息/除权扭曲，涨停判定与市值近似
  均有偏差，使用前请确认数据源是否复权。
- 无官方指数成分股池，故直接用全 A 池 + 上市时长过滤。
- 免费版限速 60 次/分钟，本脚本对批量调用做了限流自动重试。

=====================================================================
三、运行方式
=====================================================================
    python stock_rs_full.py
=====================================================================
"""

import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import with_rate_retry, robust_z, neutralize, board_limit, get_name

# =====================================================================
# 可调参数区
# =====================================================================
# 四个正交因子的权重（和为 1）
W_RS = 0.40     # F1 相对强度权重
W_ACC = 0.25    # F2 加速度权重
W_LOWVOL = 0.20 # F3 低波动权重
W_DD = 0.15     # F4 距高点回撤惩罚权重（回撤越大分越低）

TOP_N = 50          # 输出候选只数（供人工挑选）
N_DAYS = 260        # 每只拉取的日 K 根数；越长越稳，最少需 >=125 根
RS_WIN = 120        # F1 相对强度的回溯窗口（交易日）
ACC_WIN = 60        # F2 加速度的回溯窗口（交易日）
VOL_WIN = 60        # F3 波动率的计算窗口（交易日）
DD_WIN = 60         # F4 距高点回撤的回溯窗口（交易日）
DD_WARN = 0.20      # 破位判据：距近 DD_WIN 日高点回撤阈值
RET10_WARN = -0.03  # 破位判据：近10日收益阈值
LB_GRACE = 3        # 连板"免费"天数：≤此连板数不惩罚（上涨初期/真强势）
LB_PEN = 0.15       # 每超出 1 板的软罚分
LB_WARN = 4         # 连板警示：≥此天数打「🔥连板」标（连板妖股特征）
MIN_BARS = RS_WIN + 5   # 有效样本最少 K 线根数（不足视为次新股/停牌，跳过）
VOL_WARN_PCT = 90   # 高波动警示的横截面分位（年化波动率超过此分位 → 警示）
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
    # 免费版无市值接口，但标的信息里有 total_shares（总股本），
    # 总市值 ≈ 最新收盘价 × total_shares。
    insts = with_rate_retry(tf.instruments.batch, all_symbols)
    total_shares = {}
    for inst in insts:
        total_shares[inst["symbol"]] = inst.get("ext", {}).get("total_shares") or 0
    print(f"② 拉取标的信息完成，含总股本的标的 {len(total_shares)} 只")

    # ---- 1.3 批量拉取日 K 线（分批 + 限流重试） ----
    # 5528 只 × 260 根单次请求过大，按 CHUNK 分批，兼顾稳定性与进度可见性。
    dfs = {}
    for i in range(0, len(all_symbols), CHUNK):
        chunk = all_symbols[i:i + CHUNK]
        part = with_rate_retry(tf.klines.batch, chunk,
                               period="1d", count=N_DAYS, as_dataframe=True)
        dfs.update(part)
        print(f"    已拉取 {min(i + CHUNK, len(all_symbols))}/{len(all_symbols)} ...")
    print(f"③ 日 K 线拉取完成，返回 {len(dfs)} 只")

    # ---- 1.4 基准指数：中证全指 K 线 ----
    # 用于计算个股相对大盘的对数超额收益。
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
results = []   # 每个元素: (名称, 代码, rs120, acc, vol_annual, mcap)
for sym in all_symbols:
    df = dfs.get(sym)
    if df is None or len(df) < MIN_BARS:
        continue  # 次新股 / 长期停牌：历史不足，跳过

    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)

    # ---- 对数日收益序列，索引设为 trade_date ----
    # 用对数收益以契合 RS 的 ln 定义，且便于跨区间累加。
    ret = np.log(close / close.shift(1))
    ret.index = df["trade_date"]

    # ---- 个股相对大盘的日超额对数收益 ----
    # 基准收益按个股交易日 reindex 对齐；个股停牌日自然产生 NaN，
    # dropna 后仅保留两者都有交易的日期，保证区间对齐。
    excess = (ret - bm_ret.reindex(ret.index)).dropna()

    if len(excess) < RS_WIN:
        continue  # 与基准对齐后历史仍不足

    name = get_name(df, sym)

    # ---- ST 过滤 ----
    if ST_EXCLUDE and "ST" in name.upper():
        continue

    # ---- F1 相对强度 RS120 ----
    # RS120 = 最近120个交易日的日超额对数收益之和
    #       = ln(C/C_120) - ln(I/I_120)
    rs120 = excess.iloc[-RS_WIN:].sum()

    # ---- F2 加速度 ACC = RS60(t) - RS60(t-60) ----
    # rs_now  = 最近60日的超额收益（动量当前水位）
    # rs_prev = 60日之前那60日的超额收益（前一区间的动量水位）
    # 两者之差即动量的一阶差分：>0 加速、<0 衰减。
    rs_now = excess.iloc[-ACC_WIN:].sum()
    rs_prev = excess.iloc[-RS_WIN:-ACC_WIN].sum()
    acc = rs_now - rs_prev

    # ---- F3 波动率（年化） ----
    # 用个股原始日收益（非超额）计算，衡量自身价格风险。
    vol_daily = ret.iloc[-VOL_WIN:].std()
    vol_annual = vol_daily * np.sqrt(252) if np.isfinite(vol_daily) else np.nan

    # ---- F4 距高点回撤（拦截"已调头/超回调"） ----
    # dd60 = 距近60日最高收盘价的回撤（不含当日，用之前60日）
    peak60 = close.iloc[-DD_WIN - 1:-1].max()
    dd60 = 1 - close.iloc[-1] / peak60 if peak60 > 0 else 0.0

    # ---- 近10日收益（判"已调头"） ----
    ret10 = close.iloc[-1] / close.iloc[-11] - 1 if len(close) >= 11 else np.nan

    # ---- 连续涨停天数 lb（连板妖股判据） ----
    # 从最新日往回数连续收涨停的天数；涨停按对应板块的涨跌停幅度 ±1% 容差判定。
    limit = board_limit(name, sym)
    lb = 0
    if limit is not None:
        day_ret = close.pct_change()
        for r in reversed(day_ret.tolist()):
            if r is None or np.isnan(r):
                break
            if r >= limit - 0.01:
                lb += 1
            else:
                break

    if not (np.isfinite(rs120) and np.isfinite(acc) and np.isfinite(vol_annual)
            and np.isfinite(dd60) and np.isfinite(ret10)):
        continue

    # ---- 总市值 = 最新收盘价 × 总股本 ----
    mcap = total_shares.get(sym, 0) * close.iloc[-1]
    if mcap <= 0:
        continue

    results.append((name, sym, rs120, acc, vol_annual, mcap, dd60, ret10, lb))

print(f"\n⑤ 有效样本（历史充足且非ST）: {len(results)} 只")

# =====================================================================
# 3. 横截面处理：市值中性化 + robust_z 归一 + 加权
# =====================================================================
rs_vals = np.array([r[2] for r in results])
acc_vals = np.array([r[3] for r in results])
vol_vals = np.array([r[4] for r in results])
mcap_vals = np.array([r[5] for r in results])
dd_vals = np.array([r[6] for r in results])
ret10_vals = np.array([r[7] for r in results])
lb_vals = np.array([r[8] for r in results])

# 市值取对数，作为中性化回归的自变量（0/缺失置 NaN）
ln_mcap = np.log(np.where(mcap_vals > 0, mcap_vals, np.nan))
lowvol_vals = -vol_vals  # 低波动因子 = 负的年化波动率
dd_neg = -dd_vals        # 回撤因子 = 负的回撤幅度（回撤越大越差）

# 四个因子分别对 ln(市值) 回归取残差 → 市值中性化
rs_neu = neutralize(rs_vals, ln_mcap)
acc_neu = neutralize(acc_vals, ln_mcap)
lowvol_neu = neutralize(lowvol_vals, ln_mcap)
dd_neu = neutralize(dd_neg, ln_mcap)

# robust_z 归一，使各因子量纲一致、可加权
z_rs = robust_z(rs_neu)
z_acc = robust_z(acc_neu)
z_low = robust_z(lowvol_neu)
z_dd = robust_z(dd_neu)

# 加权合成总分
scores = (z_rs * W_RS + z_acc * W_ACC
          + z_low * W_LOWVOL + z_dd * W_DD)

# 高波动警示阈值：横截面第 VOL_WARN_PCT 分位的年化波动率
vol_thr = np.nanpercentile(vol_vals, VOL_WARN_PCT)

# 破位判据：距高点回撤超阈值 且 近10日仍在下跌（已调头/超回调）
break_mask = (dd_vals > DD_WARN) & (ret10_vals < RET10_WARN)

# 连板软惩罚：前 LB_GRACE 板免费（保留上涨初期/真强势），之后每多一板罚分，
# 从而把连板妖股在总分中区分开，但不硬剔除。
eff_scores = scores - LB_PEN * np.maximum(0, lb_vals - LB_GRACE)

# 按有效总分降序排序（sc 展示的是罚分后的有效总分，排序与展示一致）
scored = list(zip(results, eff_scores, rs_neu, acc_neu, lowvol_neu, dd_neu, break_mask))
scored.sort(key=lambda x: x[1], reverse=True)

# =====================================================================
# 4. 输出候选表
# =====================================================================

def build_rows(entries, vol_thr):
    """把排序后的条目列表格式化为表格行。

    参数
    ----
    entries : list
        每个元素形如 ( (name, sym, rs120, acc, vol_annual, mcap,
                         dd60, ret10), sc, rs_n, acc_n, lv_n,
                         dd_n, is_break )，已按总分降序。
    vol_thr : float
        高波动警示阈值（年化波动率），用于计算 ⚠️高波 标记。

    返回
    ----
    list[tuple] : 可直接交给 print_table 的行元组列表。
    """
    rows = []
    for (name, sym, rs120, acc, vol_annual, mcap, dd60, ret10, lb), \
            sc, rs_n, acc_n, lv_n, dd_n, is_break in entries:
        flags = []
        # 高波动警示：年化波动率处于横截面最高档（不剔除，仅提示）
        if vol_annual >= vol_thr:
            flags.append("⚠️高波")
        # 破位警示：距近60日高点回撤超阈值 且 近10日仍在下跌（已调头/超回调）
        if is_break:
            flags.append("↘破位")
        # 连板妖股警示：连板天数达到阈值
        if lb >= LB_WARN:
            flags.append("🔥连板")
        flag = "/".join(flags)
        rows.append((name[:8], sym,
                     f"{rs120:>7.1%}", f"{acc:>7.1%}",
                     f"{vol_annual:>7.1%}", f"{dd60:>7.1%}",
                     f"{lb:>3d}",
                     f"{mcap / 1e8:>8.0f}", f"{sc:>6.2f}", flag))
    return rows


HEADERS = ("名称", "代码", "RS120", "加速度", "年化波动", "距高60", "连板", "市值(亿)", "总分", "提示")

# ---- 表一：全部候选（前 TOP_N，含高波警示） ----
table1 = build_rows(scored[:TOP_N], vol_thr)

# ---- 表二：去除高波后的候选（前 TOP_N） ----
# 判定口径与表一 ⚠️高波 完全一致（vol_annual >= vol_thr 即高波），
# 因此表二 = 表一剔除高波标的，供人工挑选"相对强势且波动可控"的候选。
safe = [e for e in scored if e[0][4] < vol_thr]
table2 = build_rows(safe[:TOP_N], vol_thr)

print(f"波动率警示阈值: {vol_thr:.1%}（横截面第{VOL_WARN_PCT}分位）")
print(f"表二（去除高波）可用候选数: {len(safe)}\n")

print(f"--- 表一：全部候选（前 {min(TOP_N, len(scored))}） ---")
print_table(HEADERS, table1)
print(f"\n--- 表二：去除高波（前 {min(TOP_N, len(safe))}） ---")
print_table(HEADERS, table2)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
