import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import norm_minmax, get_name

t_start = time.time()
N_DAYS = 240
W_SHARPE = 0.3
W_RECENT = 0.3
W_CONG = 0.4

with TickFlow.free() as tf:
    data = tf.universes.get("CN_Index")
    symbols = data["symbols"]
    print(f"获取到 {len(symbols)} 个指数，正在批量拉取 K 线...")
    dfs = tf.klines.batch(symbols, period="1d", count=N_DAYS, as_dataframe=True)

results = []
for sym in symbols:
    df = dfs.get(sym)
    if df is None or len(df) < 120:
        continue
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)

    ret = close.pct_change().dropna()
    ret_60 = ret.iloc[-60:]
    sharpe = ret_60.mean() / ret_60.std() * np.sqrt(252) if ret_60.std() != 0 else 0
    ret_10 = close.iloc[-1] / close.iloc[-11] - 1

    # 拥挤度 robust_z
    vol = df["volume"].astype(float)
    ema_20 = vol.ewm(span=20, adjust=False).mean()
    ema_120 = vol.ewm(span=120, adjust=False).mean()
    cong = ema_20 / ema_120
    cong_val = cong.iloc[-1]
    median = cong.median()
    mad = (cong - median).abs().median()
    robust_z = 0.6745 * (cong_val - median) / mad if mad > 0 else 0

    name = get_name(df, sym)
    results.append((name, sym, sharpe, ret_10, robust_z))

def is_bond(name):
    return any(k in name for k in ["债", "信用", "国债", "企债", "公司债", "分离债", "地方债"])

valid = [
    r for r in results
    if not is_bond(r[0])
    and np.isfinite(r[2]) and np.isfinite(r[3]) and np.isfinite(r[4])
    and abs(r[2]) < 5
]

results = valid
print(f"过滤后剩余 {len(results)} 个指数\n")

sharpe_vals = np.array([r[2] for r in results])
recent_vals = np.array([r[3] for r in results])
robust_z_vals = np.array([r[4] for r in results])

sharpe_norm = norm_minmax(sharpe_vals)
recent_norm = norm_minmax(recent_vals)
# robust_z → 拥挤度得分：只罚放量拥挤(z>0)，z=0 或缩量(z<0) 均满分，z>=3 时 0 分
cong_score = 1 - np.clip(robust_z_vals / 3, 0, 1)

scores = sharpe_norm * W_SHARPE + recent_norm * W_RECENT + cong_score * W_CONG

scored = list(zip(results, scores))
scored.sort(key=lambda x: x[1], reverse=True)

def extract_theme(name):
    prefixes = ["中证", "上证", "深证", "国证", "全指", "科创", "创业",
                "成份", "优势", "小盘", "中盘", "大盘",
                "沪深300", "中证500", "中证1000",
                "380", "1000", "500", "180", "50"]
    suffixes = ["等权", "全收益", "净收益", "R价值", "R成长", "波动", "低波"]
    for p in prefixes:
        if name.startswith(p):
            name = name[len(p):]
            break
    for s in suffixes:
        if name.endswith(s):
            name = name[:-len(s)]
            break
    return name

seen = set()
diverse = []
for (name, sym, sh, r10, rz), sc in scored:
    theme = extract_theme(name)
    if theme not in seen:
        seen.add(theme)
        diverse.append(((name, sym, sh, r10, rz), sc))

rows = []
for (name, sym, sh, r10, rz), sc in diverse[:20]:
    theme = extract_theme(name)
    flag = "⚠️过热" if rz > 2 else ("🌡偏高" if rz > 1 else "")
    rows.append((name, sym, theme, f"{sh:>6.2f}", f"{r10:>7.1%}", f"{rz:>8.2f}", f"{sc:>6.4f}", flag))

print_table(("名称", "代码", "主题", "夏普", "近10日", "robust_z", "总分", "信号"), rows)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
