"""
features_stvgp.py
產生 STVGP 使用的原始值特徵 (不做橫斷面排名)，資料來源與 features_pit.py 相同 (universe_raw.pkl)。

用法：
    python data_pipeline/features_stvgp.py --stage 55                 # -> data/processed/features_stvgp55.pkl
    python data_pipeline/features_stvgp.py --stage 55 --percentile    # -> data/processed/features_stvgp55_pct.pkl

pkl 內含兩份輸入清單的聯集，實際使用哪些由 config 挑選：
  INPUT_MAIN (19 個)：現行特徵去掉排名 + EMA 差、RSI、大盤單根報酬
  INPUT_ALT  (18 個)：以 EMA 偏離、K 棒內部結構為主的替代清單

單位：報酬、偏離、趨勢一律用小數 (0.01 = 1%)；波動度是未年化的單根對數報酬標準差。
暖機期與缺值補中性值 (見 NEUTRAL)；'active'、'filled' 遮罩與 features_pit.py 相同。
所有欄位只使用當根與之前的資料；CAPM 為日線並延遲一日。
"""
import argparse
import gzip
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data_pipeline import features_pit as fp  # noqa: E402
from src.stvgp.types import FEATURE_KIND, SIGNED_KINDS  # noqa: E402

PCT_WINDOW, PCT_MIN = 1512, 756   # 自身歷史百分位的回看長度 (約 1 年) 與最少有效根數

INPUT_MAIN = (
    'ret1', 'mret1',
    'bias_ema6', 'roc30', 'ediff_s',
    'roc240', 'roc720', 'ediff_l', 'mtrend240',
    'hv30', 'hv240', 'mvol30',
    'relvol20',
    'ibs3', 'rsi84', 'breadth240',
    'alpha20', 'alpha60',
    'beta60',
)
INPUT_ALT = (
    'ret1', 'mret1',
    'gap30', 'gap78', 'ediff_s',
    'ediff_l', 'roc720', 'mtrend240',
    'hl', 'hv240', 'mvol30',
    'relvol240',
    'clv', 'rsi84', 'breadth240',
    'alpha20', 'alpha60',
    'beta60',
)
ALL_INPUTS = tuple(dict.fromkeys(INPUT_MAIN + INPUT_ALT))

# 缺值時代表「沒有訊息」的值；未列出者為 0
NEUTRAL = {'relvol20': 1.0, 'relvol240': 1.0, 'beta60': 1.0, 'ibs3': 0.5, 'rsi84': 0.5, 'breadth240': 0.5}


def rsi(ret, n):
    """Wilder RSI，輸出 0~1。以漲跌幅 (而非價差) 計算；期間完全沒有變動 -> 0.5。"""
    up = ret.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-ret.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    den = up + dn
    return (up / den.where(den > 0)).where(den.isna() | (den > 0), 0.5)


def close_location(C, H, L):
    """收盤在當根高低區間的位置，-1 (最低) ~ 1 (最高)；H = L -> 0。"""
    rng = H - L
    return ((2 * C - H - L) / rng.where(rng > 0)).where(rng.isna() | (rng > 0), 0.0)


def log_std(price, n):
    return np.log(price / price.shift(1)).rolling(n).std(ddof=0)


def own_percentile(df):
    """每檔股票在自身過去 PCT_WINDOW 根 (含當根) 中 <= 當根值的比例，0~1；有效值不足 PCT_MIN 根 -> NaN。"""
    return df.rolling(PCT_WINDOW, min_periods=PCT_MIN).rank(method='max', pct=True)


def build_raw_features(raw, stage, percentile=False):
    """
    percentile=True：同一批欄位改用「自身歷史百分位」表示。帶正負號的種類 (SIGNED_KINDS) 再減 0.5，
    落在 [-0.5, 0.5]、0 = 自身歷史中位，和原始值版一樣用正負號表示方向；其餘落在 [0, 1]。
    """
    m = raw['membership']
    syms = [s for s in raw['symbols'] if s in set(m[m['stage'] <= stage]['symbol'])]
    bars = {k: v[syms] for k, v in raw['bars'].items()}
    daily = {k: v[syms] for k, v in raw['daily'].items()}
    idx = bars['close'].index
    active = fp.build_active(m, idx, syms, stage)
    C, H, L, V = bars['close'], bars['high'], bars['low'], bars['volume']
    filled = bars['filled'].astype(bool)

    ema = {n: fp.seeded_ema(C, n) for n in (6, 30, 78, 240, 300, 1200)}
    ret1 = C / C.shift(1) - 1.0
    f = {
        'ret1': ret1,
        'bias_ema6': C / ema[6] - 1.0,
        'gap30': C / ema[30] - 1.0,
        'gap78': C / ema[78] - 1.0,
        'ediff_s': ema[30] / ema[78] - 1.0,
        'ediff_l': ema[300] / ema[1200] - 1.0,
        'roc30': C / C.shift(30) - 1.0,
        'roc240': C / C.shift(240) - 1.0,
        'roc720': C / C.shift(720) - 1.0,
        'hl': H / L - 1.0,
        'hv30': log_std(C, 30),
        'hv240': log_std(C, 240),
        'relvol20': fp.relvol(V, 20),
        'relvol240': fp.relvol(V, 240),
        'ibs3': fp.ibs(C, H, L, 3),
        'clv': close_location(C, H, L),
        'rsi84': rsi(ret1, 84),
    }

    # 日線 CAPM -> 延遲一日 -> 對應到每根 K 棒
    bday = idx.tz_localize(None).normalize()
    dact = active.groupby(bday).first().reindex(daily['close'].index).fillna(False)
    cap = fp.capm_daily(daily['close'], dact, raw['rf'])
    for key in ('alpha20', 'alpha60', 'beta60'):
        per_bar = cap[key].shift(1).reindex(bday)
        per_bar.index = idx
        f[key] = per_bar

    # 大盤：池內且為真實報價股票的等權指數 (定義同 features_pit.market_features)。
    # 差別：股票池第一次有成分股之前視為缺值，而不是補 0 (否則歷史裡會有一段假的「大盤完全不動」)。
    pool_ret = ret1.where(active & ~filled).mean(axis=1)
    started = pool_ret.notna().cummax()
    rm = pool_ret.fillna(0.0).where(started)
    index = (1.0 + rm.fillna(0.0)).cumprod().where(started)
    valid = active & ema[240].notna()
    market = {
        'mret1': rm,
        'mtrend240': index / index.shift(240) - 1.0,
        'mvol30': log_std(index, 30),
        'breadth240': ((C > ema[240]) & valid).sum(axis=1) / valid.sum(axis=1).where(valid.sum(axis=1) > 0),
    }
    for k, s in market.items():
        f[k] = pd.DataFrame({c: s for c in C.columns})

    out = {'eval_price': ((H + L) / 2.0).ffill(), 'close': C}
    for k in ALL_INPUTS:
        v = f[k].replace([np.inf, -np.inf], np.nan)
        if percentile:
            signed = FEATURE_KIND[k] in SIGNED_KINDS
            v = own_percentile(v) - (0.5 if signed else 0.0)
            fill = 0.0 if signed else 0.5
        else:
            fill = NEUTRAL.get(k, 0.0)
        out[k] = v.where(active).fillna(fill).astype(np.float32)
    out['active'] = active
    out['filled'] = bars['filled']
    utc = idx.tz_convert('UTC').tz_localize(None)
    for k in out:
        out[k] = out[k].set_axis(utc, axis=0)
        out[k].index.name = 'time'
    return out


def summarize(out, start='2014-01-01', end='2017-12-31 23:59'):
    """指定期間內池內真實 K 棒的分位數 (常數範圍的依據)。"""
    mask = (out['active'] & ~out['filled'].astype(bool)).loc[start:end].values
    qs = (0.01, 0.05, 0.5, 0.95, 0.99)
    lines = [f"期間 {start[:10]} ~ {end[:10]} 的分位數", f"{'feature':12s}" + ''.join(f'{q:>11}' for q in qs)]
    for k in ALL_INPUTS:
        a = out[k].loc[start:end].values[mask]
        lines.append(f'{k:12s}' + ''.join(f'{x:11.5f}' for x in np.quantile(a, qs)))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, default=55)
    ap.add_argument('--percentile', action='store_true', help='改用自身歷史百分位表示 -> features_stvgp{stage}_pct.pkl')
    ap.add_argument('--raw', default=fp.RAW_PKL)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = build_raw_features(fp.load_raw(a.raw), a.stage, percentile=a.percentile)
    suffix = '_pct' if a.percentile else ''
    path = a.out or os.path.join(ROOT, 'data', 'processed', f'features_stvgp{a.stage}{suffix}.pkl')
    with gzip.open(path, 'wb') as f:
        pickle.dump(out, f)
    print(summarize(out))
    print(f"已輸出 {path}")


if __name__ == '__main__':
    main()
