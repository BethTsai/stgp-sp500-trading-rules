"""
STVGP 的數值運算。

概念上的「向量」是某個序列過去 w 根 (含當根) 的值。實作上不展開成 (T, w, N) 三維陣列，而是：
  * 向量 = 整條逐根序列 (P + T, N)，其中前 P 列是切割起點之前的歷史 (只給視窗用)。
  * 向量的逐元素運算 (加減乘除) 直接對整條序列做。
  * 只有聚合 (mean / std / slope / last) 才套用視窗，輸出 (T, N) 純量 (去掉前 P 列)。
向量型別裡沒有聚合函數，所以視窗不會疊套，P = 最大視窗 - 1 就夠。

聚合以累加和計算，耗時與 w 無關。視窗內的值完全相同時直接給精確答案
(mean = 該值、std = 0、slope = 0)，避免浮點殘差讓比較結果取決於捨入誤差
(例如日線的 alpha 在同一天 6 根 K 棒是同一個值)。
"""
import numpy as np

DIV_EPS = 1e-12   # |分母| 小於此值視為 0


# ---------------------------------------------------------------- 逐元素
def safe_div(a, b):
    """a / b；分母為 0 回傳 1 (論文 Table 2，沿用 Koza 的慣例)。"""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = np.ones(np.broadcast(a, b).shape)
    np.divide(a, b, out=out, where=np.abs(b) >= DIV_EPS)
    return out if out.ndim else float(out)


def add(a, b):
    return np.add(a, b, dtype=np.float64)


def sub(a, b):
    return np.subtract(a, b, dtype=np.float64)


def mul(a, b):
    return np.multiply(a, b, dtype=np.float64)


def if_else(cond, a, b):
    return np.where(cond, a, b)


def xor(a, b):
    return np.logical_xor(a, b)


def not_(a):
    return np.logical_not(a)


# ---------------------------------------------------------------- 聚合 (向量 -> 純量)
def _check(x, w, pad):
    if w < 2 or w - 1 > pad:
        raise ValueError(f"視窗 {w} 需要至少 {w - 1} 列歷史，目前只有 {pad}")
    if x.ndim != 2 or len(x) <= pad:
        raise ValueError(f"輸入形狀 {x.shape} 不含 {pad} 列歷史加上資料")


def _rolling_sum(x, w, pad):
    """x[t-w+1 .. t] 的和，t 從 pad 到結尾。"""
    c = np.zeros((len(x) + 1,) + x.shape[1:], dtype=x.dtype if x.dtype.kind == 'i' else np.float64)
    np.cumsum(x, axis=0, dtype=c.dtype, out=c[1:])
    return c[pad + 1:] - c[pad + 1 - w:len(x) + 1 - w]


def _constant_window(x, w, pad):
    """視窗內的值是否完全相同 (以整數計數相鄰變動次數，沒有捨入誤差)。"""
    changed = np.zeros(x.shape, dtype=np.int32)
    changed[1:] = x[1:] != x[:-1]
    # 視窗內有 w-1 組相鄰值：t-w+2 .. t
    return _rolling_sum(changed, w - 1, pad) == 0


def last(x, pad):
    return np.asarray(x[pad:], dtype=np.float64)


def mean(x, w, pad):
    x = np.asarray(x, dtype=np.float64)
    _check(x, w, pad)
    return np.where(_constant_window(x, w, pad), x[pad:], _rolling_sum(x, w, pad) / w)


def std(x, w, pad):
    """母體標準差 (ddof = 0)。"""
    x = np.asarray(x, dtype=np.float64)
    _check(x, w, pad)
    m = _rolling_sum(x, w, pad) / w
    var = _rolling_sum(x * x, w, pad) / w - m * m
    return np.where(_constant_window(x, w, pad), 0.0, np.sqrt(np.maximum(var, 0.0)))


def slope(x, w, pad):
    """視窗內最小平方法直線的總變化量 = 每根斜率 × (w - 1)，單位與 x 相同。"""
    x = np.asarray(x, dtype=np.float64)
    _check(x, w, pad)
    i = np.arange(len(x), dtype=np.float64)[:, None]
    start = i[pad - w + 1:len(x) - w + 1]                   # 各視窗第一根的列號
    num = _rolling_sum(i * x, w, pad) - (start + (w - 1) / 2.0) * _rolling_sum(x, w, pad)
    den = w * (w * w - 1) / 12.0                            # sum((k - 平均)^2), k = 0 .. w-1
    return np.where(_constant_window(x, w, pad), 0.0, num / den * (w - 1))
