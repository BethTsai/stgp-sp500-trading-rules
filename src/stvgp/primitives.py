"""
依型別表建立 STVGP 的 DEAP 算子集。

算子命名：
  向量逐元素  vadd_RET、vsub_RET、vmul_RET_REL、vdiv_RET_VOLA
  純量運算    add_RET、sub_RET、mul_RET_REL、div_RET_VOLA、if_RET
  聚合        last_RET、mean6_RET、std30_RET、slope120_RET (數字 = 視窗根數)
  比較 / 邏輯 gt_RET、lt_RET、and_、or_、xor_、not_
只註冊以目前輸入欄位實際組得出來的算子。
"""
import functools
import random

import deap.gp
import numpy as np

from src.stvgp import rolling, types as T

AGGREGATORS = ('mean', 'std', 'last', 'slope')

_EPHEMERAL = {}   # DEAP 要求同名的隨機常數在不同 pset 之間使用同一個函數物件


def _uniform(cls, ranges):
    lo, hi = ranges[0] if len(ranges) == 1 else random.choice(ranges)
    return cls(random.uniform(lo, hi))


def _constant_factory(name, cls, ranges):
    if name not in _EPHEMERAL:
        _EPHEMERAL[name] = functools.partial(_uniform, cls, ranges)
    return _EPHEMERAL[name]


def stvgp_settings(config: dict) -> dict:
    s = dict(config['tree']['stvgp'])
    s.setdefault('types', 'financial')
    s.setdefault('windows', [6, 30, 120])
    s.setdefault('aggregators', list(AGGREGATORS))
    s.setdefault('representation', 'raw')
    if s['representation'] not in ('raw', 'percentile'):
        raise ValueError(f"tree.stvgp.representation 不支援: {s['representation']} (可用: raw / percentile)")
    if s['representation'] == 'percentile' and s['types'] == 'paper':
        raise ValueError("representation: percentile 目前只支援 types: financial")
    if s['types'] not in ('financial', 'paper'):
        raise ValueError(f"tree.stvgp.types 不支援: {s['types']} (可用: financial / paper)")
    bad = [a for a in s['aggregators'] if a not in AGGREGATORS]
    if bad or not s['aggregators']:
        raise ValueError(f"tree.stvgp.aggregators 不支援: {s['aggregators']} (可用: {list(AGGREGATORS)})")
    if any(int(w) < 2 for w in s['windows']):
        raise ValueError("tree.stvgp.windows 的視窗至少要 2 根")
    return s


def history_bars(config: dict) -> int:
    """每個切割起點之前需要多少根歷史。"""
    return max(int(w) for w in stvgp_settings(config)['windows']) - 1


def _reachable(feature_cols, paper):
    """回傳 (組得出來的向量種類, 乘法規則, 除法規則)。"""
    if paper:
        return ['VEC'], {('VEC', 'VEC'): 'VEC'}, {('VEC', 'VEC'): 'VEC'}
    unknown = [c for c in feature_cols if c not in T.FEATURE_KIND]
    if unknown:
        raise ValueError(f"以下欄位沒有 STVGP 型別 (請更新 src/stvgp/types.py 的 FEATURE_KIND): {unknown}")
    kinds = {T.FEATURE_KIND[c] for c in feature_cols}
    while True:
        new = {r for rules in (T.MUL_RULES, T.DIV_RULES) for (a, b), r in rules.items() if a in kinds and b in kinds}
        if new <= kinds:
            break
        kinds |= new
    ordered = [k for k in T.FINANCIAL_KINDS if k in kinds]
    mul = {key: r for key, r in T.MUL_RULES.items() if set(key) <= kinds}
    div = {key: r for key, r in T.DIV_RULES.items() if set(key) <= kinds}
    return ordered, mul, div


def create_stvgp_pset(feature_cols: list, config: dict) -> deap.gp.PrimitiveSetTyped:
    s = stvgp_settings(config)
    paper = s['types'] == 'paper'
    windows = [int(w) for w in s['windows']]
    pad = history_bars(config)
    vec_kinds, mul_rules, div_rules = _reachable(feature_cols, paper)

    kind_of = (lambda c: 'VEC') if paper else T.FEATURE_KIND.__getitem__
    pset = deap.gp.PrimitiveSetTyped("MAIN", [T.VECTOR[kind_of(c)] for c in feature_cols], bool)
    pset.renameArguments(**{f"ARG{i}": c for i, c in enumerate(feature_cols)})

    family = {}   # 算子名稱 -> 樹生成器用的分類

    def add(fn, args, ret, name, fam):
        pset.addPrimitive(fn, args, ret, name=name)
        family[name] = fam

    add(np.logical_and, [bool, bool], bool, 'and_', 'logic')
    add(np.logical_or, [bool, bool], bool, 'or_', 'logic')
    add(rolling.xor, [bool, bool], bool, 'xor_', 'logic')
    add(rolling.not_, [bool], bool, 'not_', 'logic')

    V = T.VECTOR
    S = {k: T.SCALAR['NUM' if paper else k] for k in vec_kinds}

    # 乘、除 (向量層與純量層)
    for op, fn, rules in (('mul', rolling.mul, mul_rules), ('div', rolling.safe_div, div_rules)):
        for (a, b), r in rules.items():
            suffix = 'VEC' if paper else f'{a}_{b}'
            add(fn, [V[a], V[b]], V[r], f'v{op}_{suffix}', 'arith')
            add(fn, [S[a], S[b]], S[r], f"{op}_{'NUM' if paper else suffix}", 'arith')

    # 同種類的加、減
    for k in vec_kinds:
        add(rolling.add, [V[k], V[k]], V[k], f'vadd_{k}', 'arith')
        add(rolling.sub, [V[k], V[k]], V[k], f'vsub_{k}', 'arith')

    # 聚合：向量 -> 純量
    for k in vec_kinds:
        for agg in s['aggregators']:
            res = k if paper or agg != 'std' else T.STD_RESULT.get(k, k)
            ret = T.SCALAR['NUM'] if paper else T.SCALAR[res]
            if agg == 'last':
                add(functools.partial(rolling.last, pad=pad), [V[k]], ret, f'last_{k}', 'agg')
            else:
                fn = getattr(rolling, agg)
                for w in windows:
                    add(functools.partial(fn, w=w, pad=pad), [V[k]], ret, f'{agg}{w}_{k}', 'agg')

    # 純量：加減、IF_ELSE、比較、常數
    scalar_kinds = ['NUM'] if paper else vec_kinds
    for k in scalar_kinds:
        sk = T.SCALAR[k]
        add(rolling.add, [sk, sk], sk, f'add_{k}', 'arith')
        add(rolling.sub, [sk, sk], sk, f'sub_{k}', 'arith')
        add(rolling.if_else, [bool, sk, sk], sk, f'if_{k}', 'if')
        add(np.greater, [sk, sk], bool, f'gt_{k}', 'compare')
        add(np.less, [sk, sk], bool, f'lt_{k}', 'compare')

        if paper:
            # 沒有型別可決定常數的尺度：每個常數先隨機挑一個輸入種類的範圍再抽值
            present = {T.FEATURE_KIND[c] for c in feature_cols}
            present |= {r for (a, b), r in T.DIV_RULES.items() if a in present and b in present}
            ranges = [T.CONST_RANGE[p] for p in T.FINANCIAL_KINDS if p in present]
            cname = 'stvgp_c_NUM_' + '_'.join(p for p in T.FINANCIAL_KINDS if p in present)
        elif s['representation'] == 'percentile':
            ranges = [T.PCT_CONST_RANGE[k]]
            cname = f'stvgp_c_pct_{k}'
        else:
            ranges = [T.CONST_RANGE[k]]
            cname = f'stvgp_c_{k}'
        pset.addEphemeralConstant(cname, _constant_factory(cname, sk, ranges), sk)
        if paper or k in T.ZERO_KINDS:
            pset.addTerminal(sk(0.0), sk, name=f'zero_{k}')

    pset.stvgp_family = family
    pset.stvgp_data_terminals = set(feature_cols)
    return pset
