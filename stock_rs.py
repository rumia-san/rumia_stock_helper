import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import with_rate_retry, robust_z, neutralize, get_name

t_start = time.time()
# v1: 中证800代理选股
# F1 相对强度 RS120 = ln(C/C_120) - ln(I/I_120)（相对中证全指）
# F2 加速度 ACC   = RS60(t) - RS60(t-60)，动量斜率/拐点
# F3 低波动       = -年化波动率(近60日)
# 三因子均做市值中性化(对 ln(总市值) 回归取残差)，robust_z 归一后加权
W_RS = 0.5
W_ACC = 0.3
W_LOWVOL = 0.2
TOP_N = 30
N_DAYS = 260
RS_WIN = 120
ACC_WIN = 60
VOL_WIN = 60
VOL_WARN_PCT = 90

with TickFlow.free() as tf:
    data = tf.universes.get("CN_Equity_A")
    all_symbols = data["symbols"]
    print(f"获取 A 股 {len(all_symbols)} 只，拉取股本与最新价以近似中证800...")

    insts = with_rate_retry(tf.instruments.batch, all_symbols)
    total_shares = {}
    for inst in insts:
        total_shares[inst["symbol"]] = inst.get("ext", {}).get("total_shares") or 0

    dfs_latest = with_rate_retry(tf.klines.batch, all_symbols, period="1d", count=3, as_dataframe=True)

    mcaps = {}
    for sym, df in dfs_latest.items():
        if df is None or len(df) == 0 or total_shares.get(sym, 0) <= 0:
            continue
        df = df.sort_values("trade_date")
        close = df["close"].astype(float).iloc[-1]
        if not np.isfinite(close) or close <= 0:
            continue
        mcaps[sym] = close * total_shares[sym]

    ranked = sorted(mcaps.items(), key=lambda kv: kv[1], reverse=True)
    symbols = [s for s, _ in ranked[:800]]
    mcap_map = dict(ranked)
    print(f"按总市值选取前 {len(symbols)} 只作为中证800代理\n")

    bm = with_rate_retry(tf.klines.get, "000985.SH", period="1d", count=N_DAYS, as_dataframe=True)
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    bm_close = bm["close"].astype(float)
    bm_ret = np.log(bm_close / bm_close.shift(1)).dropna()
    bm_ret.index = bm["trade_date"].iloc[1:]

    print(f"基准中证全指(000985.SH) {len(bm)} 根 K 线，拉取成分股 K 线...")
    dfs = with_rate_retry(tf.klines.batch, symbols, period="1d", count=N_DAYS, as_dataframe=True)

results = []
for sym in symbols:
    df = dfs.get(sym)
    if df is None or len(df) < RS_WIN + 5:
        continue
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)
    ret = np.log(close / close.shift(1))
    ret.index = df["trade_date"]
    excess = (ret - bm_ret.reindex(ret.index)).dropna()

    if len(excess) < RS_WIN:
        continue
    name = get_name(df, sym)

    rs120 = excess.iloc[-RS_WIN:].sum()
    rs_now = excess.iloc[-ACC_WIN:].sum()
    rs_prev = excess.iloc[-RS_WIN:-ACC_WIN].sum()
    acc = rs_now - rs_prev

    vol_daily = ret.iloc[-VOL_WIN:].std()
    vol_annual = vol_daily * np.sqrt(252) if np.isfinite(vol_daily) else np.nan

    if not (np.isfinite(rs120) and np.isfinite(acc) and np.isfinite(vol_annual)):
        continue

    mcap = mcap_map.get(sym, np.nan)
    if not (np.isfinite(mcap) and mcap > 0):
        continue
    results.append((name, sym, rs120, acc, vol_annual, mcap))

print(f"有效样本: {len(results)} 个\n")

rs_vals = np.array([r[2] for r in results])
acc_vals = np.array([r[3] for r in results])
vol_vals = np.array([r[4] for r in results])
mcap_vals = np.array([r[5] for r in results])

ln_mcap = np.log(np.where(mcap_vals > 0, mcap_vals, np.nan))
lowvol_vals = -vol_vals

rs_neu = neutralize(rs_vals, ln_mcap)
acc_neu = neutralize(acc_vals, ln_mcap)
lowvol_neu = neutralize(lowvol_vals, ln_mcap)

z_rs = robust_z(rs_neu)
z_acc = robust_z(acc_neu)
z_low = robust_z(lowvol_neu)

scores = z_rs * W_RS + z_acc * W_ACC + z_low * W_LOWVOL

vol_thr = np.nanpercentile(vol_vals, VOL_WARN_PCT)
scored = list(zip(results, scores, rs_neu, acc_neu, lowvol_neu))
scored.sort(key=lambda x: x[1], reverse=True)

rows = []
for (name, sym, rs120, acc, vol_annual, mcap), sc, rs_n, acc_n, lv_n in scored[:TOP_N]:
    flags = []
    if vol_annual >= vol_thr:
        flags.append("⚠️高波")
    if lv_n < 0 and rs_n > 0:
        flags.append("动量/低波背离")
    flag = "/".join(flags)
    rows.append((name[:8], sym, f"{rs120:>7.1%}", f"{acc:>7.1%}",
                 f"{vol_annual:>7.1%}", f"{mcap / 1e8:>9.0f}",
                 f"{sc:>6.2f}", flag))

print(f"波动率警示阈值: {vol_thr:.1%} (横截面第{VOL_WARN_PCT}分位)\n")
print_table(("名称", "代码", "RS120", "加速度", "年化波动", "市值(亿)", "总分", "提示"), rows)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
