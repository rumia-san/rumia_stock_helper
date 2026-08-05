import os
import sys
import time
import numpy as np
from tickflow import TickFlow
from table import print_table
from rs_lib import get_name

t_start = time.time()

raw = os.environ.get("STOCKS", "")
if not raw.strip():
    print("请设置环境变量 STOCKS，逗号分隔，例如：600125.SH,600150.SH", file=sys.stderr)
    sys.exit(1)
symbols = [s.strip() for s in raw.split(",") if s.strip()]
N_DAYS = 750

with TickFlow.free() as tf:
    dfs = tf.klines.batch(symbols, period="1d", count=N_DAYS, as_dataframe=True)

rows = []
for sym in symbols:
    df = dfs.get(sym)
    if df is None or len(df) < 130:
        continue
    df = df.sort_values("trade_date").reset_index(drop=True)
    ema_20 = df["amount"].ewm(span=20, adjust=False).mean()
    ema_120 = df["amount"].ewm(span=120, adjust=False).mean()
    ratio = ema_20 / ema_120

    current = ratio.iloc[-1]
    if not np.isfinite(current):
        continue
    pct = ratio.rank(pct=True).iloc[-1]
    lo, hi = ratio.min(), ratio.max()
    name = get_name(df, sym)

    rows.append((name, sym, f"{current:.4f}", f"{pct:.1%}", f"[{lo:.4f}, {hi:.4f}]"))

print_table(("名称", "代码", "拥挤度", "百分位", "区间"), rows)

print(f"\n运行时长: {time.time() - t_start:.2f}s")
