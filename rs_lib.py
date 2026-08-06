# -*- coding: utf-8 -*-
"""rs_lib.py — 动量 / 超买超卖 / 拥挤度等策略脚本的公共纯函数库。

无状态、不访问网络，供 stock_rs*.py / etf_*.py / index_scan.py 复用，
避免同款代码在多个脚本中各自维护（改一处、处处生效）。
"""

import time
import re
import numpy as np
from tickflow._exceptions import RateLimitError


def get_name(df, sym):
    """从 K 线末行的 name 列提取标的名称，缺失/非字符串时回退为代码。"""
    name = df.iloc[-1].get("name", sym)
    return name if isinstance(name, str) and name else sym


def with_rate_retry(fn, *args, retries=8, **kwargs):
    """包装 TickFlow 调用：遇免费版限流(RateLimitError)时按提示等待重试。"""
    for _ in range(retries):
        try:
            return fn(*args, **kwargs)
        except RateLimitError as e:
            # 从错误信息解析建议等待毫秒数，例如 "请 15338ms 后重试"
            m = re.search(r"(\d+)ms", str(e))
            wait = (int(m.group(1)) / 1000 + 1) if m else 2.0
            print(f"    限流，等待 {wait:.1f}s 重试...")
            time.sleep(wait)
    raise RuntimeError(f"重试 {retries} 次仍限流")


def robust_z(arr):
    """横截面 robust_z 标准化：0.6745*(x - 中位数)/MAD，抗极端值。

    相比普通 z-score，中位数/MAD 对极端值稳健。
    """
    arr = np.asarray(arr, dtype=float)
    median = np.nanmedian(arr)
    mad = np.nanmedian(np.abs(arr - median))
    if mad == 0 or np.isnan(mad):
        return np.zeros_like(arr)
    return 0.6745 * (arr - median) / mad


def neutralize(factor, ln_mcap):
    """市值中性化：对 ln(总市值) 做一元线性回归，返回残差。

    残差 = 因子值中与市值不相关的部分，从而剥离规模风格。
    """
    valid = np.isfinite(factor) & np.isfinite(ln_mcap)
    if valid.sum() < 20:
        # 有效样本过少，回归不可靠：返回原始因子（不做中性化），避免整列被清零
        return factor.copy()
    slope, intercept = np.polyfit(ln_mcap[valid], factor[valid], 1)
    resid = factor - (intercept + slope * ln_mcap)  # 对全部样本计算残差
    resid[~valid] = np.nan
    return resid


def norm_minmax(arr):
    """min-max 归一化到 [0,1]：0 映射到最小值，1 映射到最大值。"""
    arr = np.asarray(arr, dtype=float)
    lo = np.nanmin(arr)
    hi = np.nanmax(arr)
    return (arr - lo) / (hi - lo) if hi != lo else np.zeros_like(arr)


def calc_rsi(close, period=14):
    """Wilder RSI(period)，返回最新值（0~100，全涨=100）。"""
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


def board_limit(name, sym):
    """按主板/板块返回个股涨跌停幅度（涨停判据用），未知返回 None。
    """
    code = sym.split(".")[0]
    if code.startswith(("43", "83", "87", "92")):
        limit = 0.30
    elif code.startswith(("300", "301", "688", "689")):
        limit = 0.20
    elif code.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        limit = 0.10
    else:
        return None
    return limit


def excess_log_ret(df, bm_ret):
    """从 K 线 df 计算对数日收益与相对基准的日超额收益。

    参数
    ----
    df : DataFrame
        含 trade_date / close 列，未排序时内部自动按 trade_date 排序。
    bm_ret : pandas.Series
        基准日对数收益，索引为 trade_date。

    返回
    ----
    (close, ret, excess) :
      close  = 收盘价序列（RangeIndex）
      ret    = 日对数收益，索引为 trade_date
      excess = ret 与基准按交易日对齐后的日超额对数收益（停牌日剔除）
    """
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)
    ret = np.log(close / close.shift(1))
    ret.index = df["trade_date"]
    excess = (ret - bm_ret.reindex(ret.index)).dropna()
    return close, ret, excess


def momentum_factors(df, bm_ret, rs_win, acc_win, vol_win, dd_win, ret_win=10):
    """长周期动量族因子：RS / 加速度 ACC / 年化波动 / 距高回撤 / 近N日收益。

    参数
    ----
    df / bm_ret : 同 excess_log_ret。
    rs_win  : F1 相对强度回溯窗口（交易日）。
    acc_win : F2 加速度回溯窗口；加速度 = 近acc_win超额 - 前acc_win超额。
    vol_win : F3 年化波动率的计算窗口。
    dd_win  : F4 距高回撤的窗口（不含当日）。
    ret_win : 近 N 日收益窗口（破位判据用）。

    返回
    ----
    与基准对齐后历史不足（len(excess) < rs_win）时返回 None，由调用方跳过。
    否则返回 (rs, acc, vol_annual, dd, ret_n)。
    """
    close, ret, excess = excess_log_ret(df, bm_ret)
    if len(excess) < rs_win:
        return None
    rs = excess.iloc[-rs_win:].sum()
    acc = excess.iloc[-acc_win:].sum() - excess.iloc[-rs_win:-acc_win].sum()
    vol_daily = ret.iloc[-vol_win:].std()
    vol_annual = vol_daily * np.sqrt(252) if np.isfinite(vol_daily) else np.nan
    peak = close.iloc[-dd_win - 1:-1].max()
    dd = 1 - close.iloc[-1] / peak if peak > 0 else np.nan
    ret_n = (close.iloc[-1] / close.iloc[-ret_win - 1] - 1
             if len(close) >= ret_win + 1 else np.nan)
    return rs, acc, vol_annual, dd, ret_n


def bollinger_pct_b(close, win=20, k=2):
    """布林带 %B = (C - 下轨)/(上轨 - 下轨)。

    >1 表示越过上轨（偏离 k 倍σ），属极端拉伸（超买警示用）；
    带宽为 0 或非有限时返回 np.nan。
    """
    ma = close.rolling(win).mean().iloc[-1]
    sd = close.rolling(win).std().iloc[-1]
    upper = ma + k * sd
    lower = ma - k * sd
    return (close.iloc[-1] - lower) / (upper - lower) if (upper - lower) > 0 else np.nan


def count_limit_boards(close, limit):
    """从最新日往回数连续收涨跌停的天数（按 limit±1% 容差判定）。

    limit 为 None（涨跌停幅度未知）时返回 0。
    """
    if limit is None:
        return 0
    day_ret = close.pct_change()
    lb = 0
    for r in reversed(day_ret.tolist()):
        if r is None or np.isnan(r):
            break
        if r >= limit - 0.01:
            lb += 1
        else:
            break
    return lb


# 基金公司名单（按名称长度倒序，用于从 ETF 名称中提取主题）
FUNDS = sorted(["万家", "东财", "中金", "中银", "兴业", "兴银", "前海开源", "华夏", "华安",
                "华宝", "华泰柏瑞", "南方", "博时", "嘉实", "国泰", "国联安", "天弘", "富国",
                "工银", "平安", "广发", "建信", "招商", "摩根", "方正富邦", "易方达", "景顺",
                "永赢", "汇添富", "浦银", "鑫元", "银华", "鹏华", "鹏扬", "中信保诚", "方正",
                "蜂巢", "创金合信", "国寿安保", "大成", "长城", "海富通", "长盛", "金鹰",
                "新华"], key=len, reverse=True)


def extract_theme(name):
    """从 ETF 全名中剥离基金公司前缀/后缀，提取投资主题关键词。"""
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


def is_bond_or_money(name):
    """过滤债类 / 货币类 ETF（相对大盘超额收益对它们无意义）。"""
    return any(k in name for k in ["债", "短融", "日利", "货币"])


# 指数池中近乎走平的特殊序列指数（动量无意义），各指数脚本统一排除
INDEX_EXCLUDE_SYMBOLS = {"399298.SZ", "399299.SZ"}


def extract_index_theme(name):
    """从指数全名中剥离常见前缀/后缀，提取主题关键词。"""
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


def is_index_bond(name):
    """过滤债券类指数（相对大盘超额收益对它们无意义）。"""
    return any(k in name for k in ["债", "信用", "国债", "企债", "公司债", "分离债", "地方债"])
