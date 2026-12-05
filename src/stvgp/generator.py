"""
STVGP 的樹生成與子樹突變。

DEAP 內建生成器在這套型別下會出問題：純量型別的葉節點只有常數 (特徵要經過聚合才能進到純量層)，
容易長出「常數比常數」；RATIO 向量型別沒有任何葉節點，生成時會直接報錯。這裡改成：
  1. 事先算出每個型別至少需要幾層才能收尾，只挑在剩餘深度內完成得了的算子。
  2. 每個比較與二元運算至少有一側含有輸入欄位 (資料)，不會產生純常數的子式。
  3. 先均勻抽「算子分類」(邏輯 / 比較 / 運算 / 聚合 / IF / 葉節點) 再抽算子，
     否則數量最多的比較算子會把邏輯算子擠掉。
  4. 比較與二元運算中不要求含資料的那一側，有 CONST_SIDE_PROB 的機率直接放常數 (門檻值)。
"""
import random
from collections import defaultdict

from deap import gp

CONST_SIDE_PROB = 0.5
INF = 10 ** 6


class TypedGenerator:
    def __init__(self, pset):
        self.pset = pset
        self.family = pset.stvgp_family
        data = pset.stvgp_data_terminals
        self.types = sorted(set(pset.primitives) | set(pset.terminals), key=lambda t: t.__name__)
        self.data_terms = {t: [x for x in pset.terminals.get(t, []) if getattr(x, 'value', None) in data]
                           for t in self.types}
        self.const_terms = {t: [x for x in pset.terminals.get(t, []) if x not in self.data_terms[t]]
                            for t in self.types}
        self.prims = {t: list(pset.primitives.get(t, [])) for t in self.types}
        self._solve_min_depth()

    # -------------------------------------------------------------- 最小深度
    def _needs_data_arg(self, prim):
        """這個算子的引數中，至少要有一個 (IF 以外) 或條件 (IF) 含資料。回傳可擔任資料側的引數位置。"""
        if self.family[prim.name] == 'if':
            return [0]
        return list(range(len(prim.args)))

    def _prim_cost(self, prim, data_pos):
        """以 data_pos 為資料側時，這個算子的最小深度。"""
        return 1 + max((self.min_data[a] if i == data_pos else self.min_any[a]) for i, a in enumerate(prim.args))

    def _solve_min_depth(self):
        self.min_data = {t: 0 if self.data_terms[t] else INF for t in self.types}
        self.min_any = {t: 0 if (self.data_terms[t] or self.const_terms[t]) else INF for t in self.types}
        changed = True
        while changed:
            changed = False
            for t in self.types:
                for p in self.prims[t]:
                    c = min(self._prim_cost(p, i) for i in self._needs_data_arg(p))
                    if c < self.min_data[t]:
                        self.min_data[t], changed = c, True
                    if c < self.min_any[t]:
                        self.min_any[t], changed = c, True

    # -------------------------------------------------------------- 生成
    def _choose(self, type_, depth, height, min_, full, need_data):
        remaining = height - depth
        terms = self.data_terms[type_] + ([] if need_data else self.const_terms[type_])
        groups = defaultdict(list)
        for p in self.prims[type_]:
            if min(self._prim_cost(p, i) for i in self._needs_data_arg(p)) <= remaining:
                groups[self.family[p.name]].append(p)
        if terms and (not groups or (not full and depth >= min_)):
            groups['terminal'] = terms
        if not groups:
            raise IndexError(f"型別 {type_.__name__} 在剩餘深度 {remaining} 內無法完成")
        return random.choice(groups[random.choice(sorted(groups))])

    def _expand(self, expr, type_, depth, height, min_, full, need_data):
        node = self._choose(type_, depth, height, min_, full, need_data)
        if not isinstance(node, gp.Primitive):
            expr.append(node() if type(node) is gp.MetaEphemeral else node)
            return
        expr.append(node)
        options = [i for i in self._needs_data_arg(node) if self._prim_cost(node, i) <= height - depth]
        data_pos = random.choice(options)
        threshold_side = self.family[node.name] in ('compare', 'arith', 'if')
        for i, arg in enumerate(node.args):
            child_data = i == data_pos
            if (not child_data and threshold_side and self.const_terms[arg]
                    and random.random() < CONST_SIDE_PROB):
                c = random.choice(self.const_terms[arg])
                expr.append(c() if type(c) is gp.MetaEphemeral else c)
                continue
            self._expand(expr, arg, depth + 1, height, min_, full, child_data)

    def generate(self, min_, max_, full, type_=None, need_data=True):
        type_ = type_ or self.pset.ret
        floor = self.min_data[type_] if need_data else self.min_any[type_]
        height = max(random.randint(min_, max_), floor)
        expr = []
        self._expand(expr, type_, 0, height, min_, full, need_data)
        return expr


def gen_half_and_half(generator, min_, max_, pset=None, type_=None):
    """ramped half-and-half。pset 參數只為了符合 DEAP 呼叫慣例。"""
    return generator.generate(min_, max_, random.random() < 0.5, type_)


def mut_subtree(individual, generator, min_=0, max_=2):
    """
    子樹替換突變。被換掉的子樹含有輸入欄位時，新子樹也必須含有；
    否則 (換掉的是常數子式) 新子樹可以是常數。
    """
    index = random.randrange(len(individual))
    slice_ = individual.searchSubtree(index)
    data = generator.pset.stvgp_data_terminals
    had_data = any(getattr(n, 'value', None) in data for n in individual[slice_])
    individual[slice_] = generator.generate(min_, max_, True, individual[index].ret, need_data=had_data)
    return individual,
