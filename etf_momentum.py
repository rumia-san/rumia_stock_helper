import time
import re
import numpy as np
from wcwidth import wcswidth
from tickflow import TickFlow

t_start = time.time()
# v4c: 改用 RSI(14) 判断超买超卖替代拥挤度，不参与总分
W_SHARPE = 0.5
W_RECENT = 0.5
W_CONG = 0.0

def calc_rsi(close, period=14):
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0).astype(float)
    loss = np.where(delta < 0, -delta, 0).astype(float)
    avg_gain = np.mean(gain[:period])
    avg_loss = np.mean(loss[:period])
    for i in range(period, len(gain)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)

with TickFlow.free() as tf:
    data = tf.universes.get("CN_ETF")
    symbols = data["symbols"]
    print(f"获取到 {len(symbols)} 个 ETF，批量拉取 K 线...")
    dfs = tf.klines.batch(symbols, period="1d", count=240, as_dataframe=True)

results = []
for sym in symbols:
    df = dfs.get(sym)
    if df is None or len(df) < 20:
        continue
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)

    ret = close.pct_change().dropna()
    n = min(60, len(ret))
    ret_n = ret.iloc[-n:]
    sharpe = ret_n.mean() / ret_n.std() * np.sqrt(252) if ret_n.std() != 0 else 0

    ret_5 = close.iloc[-1] / close.iloc[-6] - 1 if len(df) >= 6 else close.iloc[-1] / close.iloc[0] - 1

    rsi = calc_rsi(close.values, period=14)

    name = df.iloc[-1].get("name", sym)
    if "债" in name or "短融" in name or "日利" in name or "货币" in name:
        continue
    results.append((name, sym, sharpe, ret_5, rsi))

print(f"有效 ETF: {len(results)} 个（已过滤债类/货币）\n")

sharpe_vals = np.array([r[2] for r in results])
recent_vals = np.array([r[3] for r in results])

def norm_minmax(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo) if hi != lo else np.zeros_like(arr)

sharpe_norm = norm_minmax(sharpe_vals)
recent_norm = norm_minmax(recent_vals)

scores = sharpe_norm * W_SHARPE + recent_norm * W_RECENT

scored = list(zip(results, scores))
scored.sort(key=lambda x: x[1], reverse=True)

def pad(s, width):
    return s + " " * max(0, width - wcswidth(s))

FUNDS = sorted(["万家","东财","中金","中银","兴业","兴银","前海开源","华夏","华安",
                "华宝","华泰柏瑞","南方","博时","嘉实","国泰","国联安","天弘","富国",
                "工银","平安","广发","建信","招商","摩根","方正富邦","易方达","景顺",
                "永赢","汇添富","浦银","鑫元","银华","鹏华","鹏扬","中信保诚","方正",
                "蜂巢","创金合信","国寿安保","大成","长城","海富通","长盛","金鹰",
                "新华"], key=len, reverse=True)

def extract_theme(name):
    for f in FUNDS:
        if name.endswith(f):
            name = name[:-len(f)]
            break
    for f in FUNDS:
        if name.startswith(f):
            name = name[len(f):]
            break
    name = name.replace("ETF联接", "").replace("ETF", "")
    for s in ["LOF", "A", "C"]:
        if name.endswith(s):
            name = name[:-len(s)]
    return name.strip()

seen = set()
diverse = []
for (name, sym, sh, r5, rsi), sc in scored:
    theme = extract_theme(name)
    if theme not in seen:
        seen.add(theme)
        diverse.append(((name, sym, sh, r5, rsi), sc))

header = f"{pad('名称', 18)} {pad('代码', 12)} {pad('主题', 16)} {'夏普':>6} {'近5日':>7} {'RSI(14)':>8} {'总分':>6}  {'版本':>4}"
print(header)
print("-" * 84)
for (name, sym, sh, r5, rsi), sc in diverse[:30]:
    theme = extract_theme(name)
    if rsi > 70:
        flag = "⚠️超买"
    elif rsi < 30:
        flag = "⬇️超卖"
    else:
        flag = ""
    line = f"{pad(name[:16], 18)} {pad(sym, 12)} {pad(theme[:14], 16)} {sh:>6.2f} {r5:>7.1%} {rsi:>7.1f} {sc:>6.4f}  {'v4c':>4} {flag}"
    print(line)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
