# Rumia Stock Helper

A股指数与 ETF 量化监测系统，通过趋势（夏普比率）、短期动量、超买超卖信号进行综合评分。

## 安装

```bash
pip install -r requirements.txt
```

数据源：[TickFlow](https://tickflow.org) 免费版（无需 API Key，每分钟限 60 次请求）。

## 使用

### ETF 动量排序

```bash
python etf_momentum.py
```

扫描全部 CN_ETF（1500+ 只），过滤债类/货币基金。按 60 天夏普 + 5 日涨幅（min-max 归一化）评分，标注 RSI(14) 超买（>70）/超卖（<30）。

### 指数扫描

```bash
python index_scan.py
```

扫描 611 个 CN 指数（中证/深证/上证），按 60 天夏普 + 10 日涨幅 + 拥挤度 robust_z 评分，过滤债类指数，按主题去重。

### 自选股拥挤度监控

```bash
python stock_congestion.py
```

监控自选股的成交量拥挤度（EMA20/EMA120 robust_z），附带历史百分位参考。

## 目录结构

- `etf_momentum.py` — ETF 动量排序（生产用）
- `index_scan.py` — 指数扫描（生产用）
- `stock_congestion.py` — 自选股拥挤度（生产用）
- `temp/` — 实验脚本（不提交）
