"""盤整區間 RSI(6) / RSI(14) 跌破 30 買入的勝率回測。

用法：
    python rsi_range_backtest.py --csv-dir 資料夾   # 每檔一個 CSV（需含 date/open/high/low/close 欄位）
    python rsi_range_backtest.py --csv a.csv b.csv
    python rsi_range_backtest.py --arch-index       # 使用 arch 套件內建的 S&P 500 / NASDAQ 指數日線 (1999-2018)

方法：
- 行情狀態（以訊號當日收盤時可得的資訊判斷，不偷看未來）
    盤整：ADX(14) < 20
    上升趨勢：ADX(14) > 25 且 +DI > -DI
    下降趨勢：ADX(14) > 25 且 -DI > +DI
    其餘 (ADX 20~25) 為過渡
  另以 Choppiness Index(14) > 61.8 作為第二種盤整定義，檢查結論是否穩健。
- 訊號：RSI 由 >=30 跌破 30 的當天（只算「跌破」那一天，避免連續低檔重複計算）。
- 進場：訊號隔日開盤價買入。
- 出場（各自獨立統計）：
    持有 5 / 10 / 20 個交易日後收盤賣出；
    RSI 回升到 50 以上當天收盤賣出，最多持有 20 日。
- 勝率 = 報酬 > 0 的比例（未扣手續費與稅）。
- 基準：同一行情狀態下「任意一天」用同樣方式進出場的勝率，
  用來分辨勝率是 RSI 帶來的，還是只是該段行情本身的漂移。
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

HORIZONS = (5, 10, 20)
RSI_EXIT_LEVEL = 50
RSI_EXIT_MAX_HOLD = 20
WARMUP = 60


def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn)


def adx(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr = wilder(tr, n)
    plus_di = 100 * wilder(pd.Series(plus_dm, index=df.index), n) / atr
    minus_di = 100 * wilder(pd.Series(minus_dm, index=df.index), n) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return wilder(dx, n), plus_di, minus_di, tr


def choppiness(df, tr, n=14):
    rng = df["high"].rolling(n).max() - df["low"].rolling(n).min()
    return 100 * np.log10(tr.rolling(n).sum() / rng) / np.log10(n)


def analyze(df, symbol):
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(df) < WARMUP + 40:
        return None
    a, pdi, mdi, tr = adx(df)
    chop = choppiness(df, tr)
    regime = np.select([a < 20, (a > 25) & (pdi > mdi), (a > 25) & (mdi >= pdi)],
                       ["盤整", "上升趨勢", "下降趨勢"], "過渡")

    out = pd.DataFrame({"symbol": symbol, "date": df["date"], "regime": regime,
                        "chop_range": chop > 61.8})
    entry = df["open"].shift(-1)
    for h in HORIZONS:
        out[f"ret{h}"] = df["close"].shift(-h) / entry - 1

    close = df["close"].to_numpy()
    for n in (6, 14):
        r = rsi(df["close"], n)
        out[f"sig{n}"] = (r < 30) & (r.shift() >= 30)
        rv = r.to_numpy()
        ret_exit = np.full(len(df), np.nan)
        hold = np.full(len(df), np.nan)
        for t in np.flatnonzero(out[f"sig{n}"].to_numpy()):
            last = t + RSI_EXIT_MAX_HOLD
            if last >= len(df):
                continue
            k = next((k for k in range(t + 1, last + 1) if rv[k] > RSI_EXIT_LEVEL), last)
            ret_exit[t] = close[k] / entry.iat[t] - 1
            hold[t] = k - t
        out[f"retx{n}"] = ret_exit
        out[f"hold{n}"] = hold
    return out.iloc[WARMUP:]


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


def load_arch_indices():
    from arch.data import nasdaq, sp500
    for name, mod in (("S&P500", sp500), ("NASDAQ", nasdaq)):
        d = mod.load().reset_index()
        d.columns = [c.strip().lower() for c in d.columns]
        yield name, d


def stats(ret):
    ret = ret.dropna()
    if len(ret) == 0:
        return dict(n=0, win=np.nan, avg=np.nan, med=np.nan, pf=np.nan)
    gains, losses = ret[ret > 0].sum(), -ret[ret < 0].sum()
    return dict(n=len(ret), win=(ret > 0).mean() * 100, avg=ret.mean() * 100,
                med=ret.median() * 100, pf=gains / losses if losses > 0 else np.inf)


def fmt_row(label, s, base=None):
    edge = f"{s['win'] - base:+.1f}" if base is not None and s["n"] else "-"
    return (f"| {label} | {s['n']:,} | {s['win']:.1f}% | {edge} | "
            f"{s['avg']:+.2f}% | {s['med']:+.2f}% | {s['pf']:.2f} |")


def report(all_rows, title):
    print(f"\n## {title}\n")
    print(f"資料：{all_rows['symbol'].nunique()} 檔，{len(all_rows):,} 個交易日，"
          f"{all_rows['date'].min():%Y-%m-%d} ~ {all_rows['date'].max():%Y-%m-%d}\n")
    regimes = ["盤整", "上升趨勢", "下降趨勢", "過渡"]
    share = all_rows["regime"].value_counts(normalize=True) * 100
    print("行情狀態占比：" + "，".join(f"{r} {share.get(r, 0):.0f}%" for r in regimes) + "\n")

    header = ("| 狀態 | 訊號數 | 勝率 | 勝率-基準 (pp) | 平均報酬 | 中位數 | 獲利因子 |\n"
              "|---|---:|---:|---:|---:|---:|---:|")
    for n in (6, 14):
        sig = all_rows[all_rows[f"sig{n}"]]
        for h in HORIZONS:
            print(f"### RSI({n}) 跌破 30，持有 {h} 日\n")
            print(header)
            for r in regimes:
                base = stats(all_rows.loc[all_rows["regime"] == r, f"ret{h}"])["win"]
                print(fmt_row(r, stats(sig.loc[sig["regime"] == r, f"ret{h}"]), base))
            base = stats(all_rows.loc[all_rows["chop_range"], f"ret{h}"])["win"]
            print(fmt_row("盤整(CHOP>61.8)", stats(sig.loc[sig["chop_range"], f"ret{h}"]), base))
            print(fmt_row("不分狀態", stats(sig[f"ret{h}"]), stats(all_rows[f"ret{h}"])["win"]))
            print()
        print(f"### RSI({n}) 跌破 30，RSI 回到 {RSI_EXIT_LEVEL} 出場（最長 {RSI_EXIT_MAX_HOLD} 日）\n")
        print(header.replace("獲利因子 |", "獲利因子 | 平均持有日 |") + "---:|")
        for r in regimes + ["盤整(CHOP>61.8)", "不分狀態"]:
            if r == "盤整(CHOP>61.8)":
                s = sig[sig["chop_range"]]
            elif r == "不分狀態":
                s = sig
            else:
                s = sig[sig["regime"] == r]
            print(fmt_row(r, stats(s[f"retx{n}"])) + f" {s[f'hold{n}'].mean():.1f} |")
        print()

    for n in (6, 14):
        sig = all_rows[all_rows[f"sig{n}"] & (all_rows["regime"] == "盤整")]
        base = all_rows[all_rows["regime"] == "盤整"]
        print(f"### 盤整中 RSI({n}) 跌破 30、持有 10 日：逐年\n")
        print("| 年 | 訊號數 | 勝率 | 基準勝率 | 平均報酬 |\n|---|---:|---:|---:|---:|")
        for y, g in sig.groupby(sig["date"].dt.year):
            s = stats(g["ret10"])
            b = stats(base.loc[base["date"].dt.year == y, "ret10"])
            print(f"| {y} | {s['n']:,} | {s['win']:.1f}% | {b['win']:.1f}% | {s['avg']:+.2f}% |")
        print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv-dir")
    p.add_argument("--csv", nargs="*", default=[])
    p.add_argument("--arch-index", action="store_true")
    p.add_argument("--title", default="回測結果")
    args = p.parse_args()

    frames = []
    paths = list(args.csv)
    if args.csv_dir:
        paths += sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))
    for path in paths:
        sym = os.path.basename(path).split("_")[0].removesuffix(".csv")
        res = analyze(load_csv(path), sym)
        if res is not None:
            frames.append(res)
    if args.arch_index:
        for name, d in load_arch_indices():
            frames.append(analyze(d, name))
    if not frames:
        p.error("沒有可用的資料")
    report(pd.concat(frames, ignore_index=True), args.title)


if __name__ == "__main__":
    main()
