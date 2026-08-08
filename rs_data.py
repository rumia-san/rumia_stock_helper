# -*- coding: utf-8 -*-
"""rs_data.py — TickFlow 免费版数据获取管道（网络层）。

把各动量脚本里重复的「获取池 → 拉标的信息 → 分批拉日K线 → 拉基准指数」
收编为可复用函数，脚本只需在 with TickFlow.free() 里按需调用。

依赖 rs_lib.with_rate_retry 做免费版限流自动重试；本模块只负责数据获取，
不包含任何评分/因子逻辑（那些在 rs_lib.py / 各脚本里）。
"""

import numpy as np
from rs_lib import with_rate_retry


def fetch_universe(tf, universe, label="标的池"):
    """获取标的池 symbols 列表。

    参数
    ----
    tf : tickflow.TickFlow
    universe : str
        标的池标识，如 "CN_Equity_A" / "CN_ETF" / "CN_Index"。
    label : str
        打印前缀（含序号），实际格式为 f"{label} {n} 只"。

    返回
    ----
    list[str] : 标的代码列表。
    """
    data = tf.universes.get(universe)
    symbols = data["symbols"]
    print(f"{label} {len(symbols)} 只")
    return symbols


def fetch_shares(tf, symbols, label="标的信息完成"):
    """批量拉取 total_shares（总股本/基金份额），用于估算市值/规模。

    参数
    ----
    tf : tickflow.TickFlow
    symbols : list[str]
    label : str
        打印前缀（含序号），实际格式为 f"{label} {n} 只"。

    返回
    ----
    dict[str, float] : {symbol: total_shares}，缺失记 0。
    """
    insts = with_rate_retry(tf.instruments.batch, symbols)
    total_shares = {}
    for inst in insts:
        total_shares[inst["symbol"]] = inst.get("ext", {}).get("total_shares") or 0
    print(f"{label} {len(total_shares)} 只")
    return total_shares


def fetch_klines(tf, symbols, count, chunk, label="日 K 线拉取完成，返回"):
    """分批批量拉取日 K 线。

    参数
    ----
    tf : tickflow.TickFlow
    symbols : list[str]
    count : int
        每只拉取的 K 线根数。
    chunk : int
        每批数量（控制单次请求大小与进度）。
    label : str
        打印前缀（含序号），实际格式为 f"{label} {n} 只"。

    返回
    ----
    dict[str, DataFrame] : {symbol: K线 DataFrame}。
    """
    dfs = {}
    for i in range(0, len(symbols), chunk):
        part = with_rate_retry(tf.klines.batch, symbols[i:i + chunk],
                               period="1d", count=count, as_dataframe=True)
        dfs.update(part)
        print(f"    已拉取 {min(i + chunk, len(symbols))}/{len(symbols)} ...")
    print(f"{label} {len(dfs)} 只")
    return dfs


def fetch_benchmark_log_ret(tf, benchmark, count, label="基准"):
    """拉取基准指数 K 线，返回基准日对数收益序列（trade_date 索引）。

    返回的是 ln(C_t / C_{t-1}) 形式的**对数收益**，供 excess_log_ret /
    momentum_factors 直接与个股对数收益相减得到日超额对数收益。
    （注意：不能改用简单收益 C_t/C_{t-1} - 1，否则超额收益求和不再等于
    累计对数超额收益。）

    参数
    ----
    tf : tickflow.TickFlow
    benchmark : str
        基准指数代码，如 "000985.SH"（中证全指）。
    count : int
        拉取的 K 线根数。
    label : str
        打印前缀（含序号），实际格式为 f"{label}({benchmark}) K 线 {n} 根"。

    返回
    ----
    pandas.Series : 基准日对数收益，索引为 trade_date。
    """
    bm = with_rate_retry(tf.klines.get, benchmark,
                         period="1d", count=count, as_dataframe=True)
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    bm_close = bm["close"].astype(float)
    bm_log_ret = np.log(bm_close / bm_close.shift(1)).dropna()
    bm_log_ret.index = bm["trade_date"].iloc[1:]  # 以 trade_date 为索引，便于对齐
    print(f"{label}({benchmark}) K 线 {len(bm)} 根")
    return bm_log_ret
