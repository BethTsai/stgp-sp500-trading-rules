"""
STVGP 檢查。用法 (專案根目錄)：python tests/test_stvgp.py
需要 data/processed/features_stvgp55.pkl；沒有時只跑不需資料的檢查。
"""
import copy
import os
import pickle
import random
import sys
import time

import numpy as np
import yaml
from numpy.lib.stride_tricks import sliding_window_view

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deap import creator, base, gp  # noqa: E402

from data_pipeline.features_stvgp import INPUT_ALT, INPUT_MAIN  # noqa: E402
from src.primitives import build_pset  # noqa: E402
from src.stvgp import rolling  # noqa: E402
from src.stvgp.generator import TypedGenerator, gen_half_and_half, mut_subtree  # noqa: E402

VARIANTS = {
    'financial/main': ('financial', 'main', None),
    'financial/alt': ('financial', 'alt', None),
    'paper/main': ('paper', 'main', None),
    'last-only/main': ('financial', 'main', ['last']),
}


def make_config(types='financial', inputs='main', aggregators=None):
    with open(os.path.join(ROOT, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['tree']['mode'] = 'stvgp'
    cfg['tree']['stvgp'].update(types=types, inputs=inputs)
    if aggregators:
        cfg['tree']['stvgp']['aggregators'] = aggregators
    return cfg


def cols_of(inputs):
    return sorted({'main': INPUT_MAIN, 'alt': INPUT_ALT}[inputs])


def test_rolling():
    rng = np.random.default_rng(0)
    pad = 119
    x = np.cumsum(rng.normal(0, 0.01, (900, 4)), axis=0) + 1.0
    x[:, 1] = np.repeat(rng.normal(0, 0.003, 150), 6)       # 像日線特徵：連續 6 根同值
    x[200:600, 2] = 0.95                                    # 長段常數
    for w in (6, 30, 120):
        v = sliding_window_view(x, w, axis=0)[pad - w + 1:]  # (T, N, w)
        k = np.arange(w) - (w - 1) / 2
        const = v.max(axis=2) == v.min(axis=2)
        ref = {'mean': v.mean(axis=2), 'std': v.std(axis=2), 'slope': (v * k).sum(axis=2) / (k * k).sum() * (w - 1)}
        for name, expect in ref.items():
            got = getattr(rolling, name)(x, w, pad)
            assert got.shape == expect.shape == (900 - pad, 4)
            err = np.abs(got - expect)[~const].max()
            assert err < 1e-7, (name, w, err)
        assert const.any()
        assert np.all(rolling.std(x, w, pad)[const] == 0) and np.all(rolling.slope(x, w, pad)[const] == 0)
        assert np.all(rolling.mean(x, w, pad)[const] == x[pad:][const])
    assert np.all(rolling.last(x, pad) == x[pad:])
    assert rolling.safe_div(3.0, 0.0) == 1.0
    assert np.all(rolling.safe_div(np.array([2.0, 5.0]), np.array([4.0, 1e-15])) == [0.5, 1.0])
    print('OK  滾動運算與展開視窗的結果一致；常數視窗與除以 0 正確')


def check_tree(tree, pset, require_data=True):
    """型別正確；require_data 時另外要求每個比較至少一側含輸入欄位。"""
    data = pset.stvgp_data_terminals

    def walk(i):
        node = tree[i]
        j, has, kids = i + 1, getattr(node, 'value', None) in data and node.arity == 0, []
        if isinstance(node, gp.Primitive):
            for arg in node.args:
                assert tree[j].ret is arg, f'型別錯誤 {node.name}: 需要 {arg.__name__} 得到 {tree[j].ret.__name__}'
                j, h = walk(j)
                kids.append(h)
            has = any(kids)
            if require_data and pset.stvgp_family[node.name] == 'compare':
                assert has, f'{node.name} 兩側都是常數'
        return j, has

    end, has = walk(0)
    assert end == len(tree) and tree[0].ret is bool
    if require_data:
        assert has


def test_trees():
    for label, (types, inputs, aggs) in VARIANTS.items():
        random.seed(1)
        cfg = make_config(types, inputs, aggs)
        cols = cols_of(inputs)
        pset = build_pset(cfg, cols)
        g = TypedGenerator(pset)
        trees = [creator.Individual(gen_half_and_half(g, 2, 6)) for _ in range(3000)]
        for t in trees:
            check_tree(t, pset)
            assert t.height <= 6
        mutated = []
        for t in trees[:1500]:
            m = mut_subtree(copy.deepcopy(t), g)[0]
            check_tree(m, pset)
            r = gp.mutNodeReplacement(copy.deepcopy(t), pset=pset)[0]
            check_tree(r, pset, require_data=False)
            mutated += [m, r]
        from src.gp_manager import custom_cxOnePoint
        const_cmp = 0
        for a, b in zip(trees[:750], trees[750:1500]):
            for c in custom_cxOnePoint(copy.deepcopy(a), copy.deepcopy(b)):
                check_tree(c, pset, require_data=False)
                try:
                    check_tree(c, pset)
                except AssertionError:
                    const_cmp += 1
        x = [np.random.default_rng(i).uniform(0.001, 1.0, (119 + 50, 3)) for i in range(len(cols))]
        for t in trees + mutated[:500]:
            out = gp.compile(t, pset)(*x)
            assert np.isscalar(out) or out.shape == (50, 3), (str(t), np.shape(out))
        back = pickle.loads(pickle.dumps(trees[:50]))
        assert [str(t) for t in back] == [str(t) for t in trees[:50]]
        sizes = np.array([len(t) for t in trees])
        used = {n.name for t in trees for n in t if isinstance(n, gp.Primitive)}
        print(f'OK  {label:15s} 算子 {pset.prims_count:3d} (3000 棵用到 {len(used)})；節點數 中位 {np.median(sizes):.0f} '
              f'95% {np.quantile(sizes, .95):.0f} 最大 {sizes.max()}；交配產生常數比較 {const_cmp}/1500')


def test_data():
    path = os.path.join(ROOT, 'data', 'processed', 'features_stvgp55.pkl')
    if not os.path.exists(path):
        print('SKIP 沒有 features_stvgp55.pkl')
        return
    from src.data_provider import DataProvider
    from src.evaluator_moo import MOOFitnessEvaluator
    os.chdir(ROOT)
    cfg = make_config()
    dp = DataProvider(cfg, mode='train')
    T, N, pad = dp.total_length, dp.num_assets, dp.history
    assert pad == 119 and all(f.shape == (pad + T, N) for f in dp.full_features_list)
    pset = build_pset(cfg, dp.feature_cols)
    g = TypedGenerator(pset)
    random.seed(2)
    trees = [creator.Individual(gen_half_and_half(g, 2, 6)) for _ in range(300)]
    funcs = [gp.compile(t, pset) for t in trees]
    full = [np.broadcast_to(f(*dp.full_features_list), (T, N)) for f in funcs]

    # 1. 無前視：把 cut 之後的資料換成亂數，cut 之前的訊號不變
    cut = T // 2
    rng = np.random.default_rng(3)
    noisy = [a.copy() for a in dp.full_features_list]
    for a in noisy:
        a[pad + cut:] = rng.uniform(-1, 1, a[pad + cut:].shape)
    for f, s in zip(funcs, full):
        assert np.array_equal(np.broadcast_to(f(*noisy), (T, N))[:cut], s[:cut])

    # 2. 切窗口後的訊號 = 整段計算後再切 (暖機歷史正確)；浮點捨入造成的差異應極少
    windows = dp.get_rsfgp_windows()
    diff = total = 0
    for f, s in zip(funcs, full):
        start = 0
        for w in windows:
            n = len(w['close'])
            part = np.broadcast_to(f(*w['feature_array']), (n, N))
            assert np.array_equal(w['close'], dp.full_close[start:start + n], equal_nan=True)
            diff += int((part != s[start:start + n]).sum())
            total += part.size
            start += n
    assert diff / total < 1e-5, diff / total

    # 3. 驗證 / 測試段的第一根就有完整視窗：和「從更早開始載入」的結果相同
    val = DataProvider(cfg, mode='val')
    early = copy.deepcopy(cfg)
    early['data']['oos_split']['val_start'] = '2017-07-01'
    long = DataProvider(early, mode='val')
    off = long.total_length - val.total_length
    vdiff = vtotal = 0
    for f in funcs:
        a = np.broadcast_to(f(*val.full_features_list), (val.total_length, N))
        b = np.broadcast_to(f(*long.full_features_list), (long.total_length, N))[off:]
        vdiff += int((a != b).sum())
        vtotal += a.size
    assert vdiff / vtotal < 1e-5, vdiff / vtotal
    print(f'OK  無前視 (300 棵)；窗口切割差異 {diff}/{total}；Val 起點暖機差異 {vdiff}/{vtotal}')

    # 4. 適應度可正常計算與耗時
    ev = MOOFitnessEvaluator(dp, cfg)
    t0 = time.time()
    scores = [ev.evaluate_tree(f, t)[0] for f, t in zip(funcs, trees)]
    sec = (time.time() - t0) / len(trees)
    assert np.all(np.isfinite(scores))
    clip = cfg['fitness']['score_clip']
    print(f'OK  適應度 {len(trees)} 棵，每棵 {sec * 1000:.1f} ms (單進程)；'
          f'初代有效 (分數 > -{clip / 2:.0f}) 的比例 {np.mean(np.array(scores) > -clip / 2):.0%}')


if __name__ == '__main__':
    if not hasattr(creator, 'FitnessMax'):
        creator.create('FitnessMax', base.Fitness, weights=(1.0,))
    if not hasattr(creator, 'Individual'):
        creator.create('Individual', gp.PrimitiveTree, fitness=creator.FitnessMax)
    test_rolling()
    test_trees()
    test_data()
