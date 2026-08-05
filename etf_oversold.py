import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import calc_rsi, extract_theme, is_bond_or_money, get_name

t_start = time.time()

with TickFlow.free() as tf:
    data = tf.universes.get("CN_ETF")
    symbols = data["symbols"]
    print(f"获取到 {len(symbols)} 个 ETF，批量拉取 K 线...")
    dfs = tf.klines.batch(symbols, period="1d", count=240, as_dataframe=True)

results = []
for sym in symbols:
    df = dfs.get(sym)
    if df is None or len(df) < 60:
        continue
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)

    ret_20 = close.iloc[-1] / close.iloc[-21] - 1

    rsi = calc_rsi(close.values, period=14)

    ma60 = close.rolling(60).mean().iloc[-1]
    bias = (close.iloc[-1] - ma60) / ma60

    vol = df["volume"].astype(float)
    vol_ma20 = vol.rolling(20).mean().iloc[-1]
    vol_shrink = 1 - vol.iloc[-1] / vol_ma20 if vol_ma20 > 0 else 0

    name = get_name(df, sym)
    if is_bond_or_money(name):
        continue
    results.append((name, sym, ret_20, rsi, bias, vol_shrink))

print(f"有效 ETF: {len(results)} 个\n")

ret_vals = np.array([r[2] for r in results])
rsi_vals = np.array([r[3] for r in results])
bias_vals = np.array([r[4] for r in results])
vol_vals = np.array([r[5] for r in results])

def oversold_score(ret, rsi, bias):
    s1 = np.clip(-ret / 0.15, 0, 1)
    s2 = np.clip((50 - rsi) / 30, 0, 1)
    s3 = np.clip(-bias / 0.10, 0, 1)
    return s1 * 0.40 + s2 * 0.35 + s3 * 0.25

scores = oversold_score(ret_vals, rsi_vals, bias_vals)

scored = list(zip(results, scores))
scored.sort(key=lambda x: x[1], reverse=True)

seen = set()
diverse = []
for (name, sym, ret_20, rsi, bias, vol_shrink), sc in scored:
    theme = extract_theme(name)
    if theme not in seen:
        seen.add(theme)
        diverse.append(((name, sym, ret_20, rsi, bias, vol_shrink), sc))

rows = []
for (name, sym, ret_20, rsi, bias, vol_shrink), sc in diverse[:30]:
    theme = extract_theme(name)
    if sc >= 0.7:
        flag = "⚠️深度"
    elif sc >= 0.5:
        flag = "🌡超卖"
    else:
        flag = ""
    signals = []
    if rsi < 30:
        signals.append("RSI")
    if ret_20 < -0.10:
        signals.append("月跌")
    if bias < -0.05:
        signals.append("破MA")
    sig = "/".join(signals) if signals else ""
    rows.append((name[:16], sym, theme[:12], f"{ret_20:>7.1%}", f"{rsi:>5.1f}",
                 f"{bias:>6.2%}", f"{vol_shrink:>4.0%}", f"{sc:>6.4f}", f"{flag}", sig))

print_table(("名称", "代码", "主题", "近20日", "RSI", "乖离率", "缩量", "超卖分", "信号", "触发"), rows)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
