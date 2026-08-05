import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import robust_z, calc_rsi, extract_theme, is_bond_or_money, get_name

t_start = time.time()
# v4c: 改用 RSI(14) 判断超买超卖替代拥挤度，不参与总分
W_SHARPE = 0.5
W_RECENT = 0.5
W_CONG = 0.0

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

    ret_5 = close.iloc[-1] / close.iloc[-6] - 1

    rsi = calc_rsi(close.values, period=14)

    name = get_name(df, sym)
    if is_bond_or_money(name):
        continue
    results.append((name, sym, sharpe, ret_5, rsi))

print(f"有效 ETF: {len(results)} 个（已过滤债类/货币）\n")

sharpe_vals = np.array([r[2] for r in results])
recent_vals = np.array([r[3] for r in results])

sharpe_norm = robust_z(sharpe_vals)
recent_norm = robust_z(recent_vals)

scores = sharpe_norm * W_SHARPE + recent_norm * W_RECENT

scored = list(zip(results, scores))
scored.sort(key=lambda x: x[1], reverse=True)

seen = set()
diverse = []
for (name, sym, sh, r5, rsi), sc in scored:
    theme = extract_theme(name)
    if theme not in seen:
        seen.add(theme)
        diverse.append(((name, sym, sh, r5, rsi), sc))

rows = []
for (name, sym, sh, r5, rsi), sc in diverse[:30]:
    theme = extract_theme(name)
    if rsi > 70:
        flag = "⚠️超买"
    elif rsi < 30:
        flag = "⬇️超卖"
    else:
        flag = ""
    rows.append((name[:16], sym, theme[:14], f"{sh:>6.2f}", f"{r5:>7.1%}",
                 f"{rsi:>7.1f}", f"{sc:>6.4f}", "v4c", flag))

print_table(("名称", "代码", "主题", "夏普", "近5日", "RSI(14)", "总分", "版本", "信号"), rows)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
