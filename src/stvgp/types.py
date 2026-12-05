"""
STVGP 的型別表。

型別 = 「量的種類」。每個種類有向量型別 V_<種類> (可取視窗) 與純量型別 S_<種類> (聚合後的單一數值)，根節點為 bool。
  financial (主線)：下列金融子型別；加減與比較只能在同種類之間，乘除只開放名單內的組合。
  paper     (消融)：只有一個向量型別 VEC 與一個純量型別 NUM，任意組合皆可 (論文原版的型別結構)。
"""

FINANCIAL_KINDS = ('RET', 'GAP', 'TREND', 'VOLA', 'REL', 'BND', 'ALPHA', 'BETA', 'CLV',
                   'RATIO_S', 'RATIO_G', 'RATIO_T')
PAPER_KINDS = ('VEC',)
PAPER_SCALAR = 'NUM'

# 輸入欄位 -> 種類 (data_pipeline/features_stvgp.py 產生的欄位)
FEATURE_KIND = {
    'ret1': 'RET', 'mret1': 'RET',
    'bias_ema6': 'GAP', 'roc30': 'GAP', 'ediff_s': 'GAP', 'gap30': 'GAP', 'gap78': 'GAP',
    'roc240': 'TREND', 'roc720': 'TREND', 'ediff_l': 'TREND', 'mtrend240': 'TREND',
    'hv30': 'VOLA', 'hv240': 'VOLA', 'mvol30': 'VOLA', 'hl': 'VOLA',
    'relvol20': 'REL', 'relvol240': 'REL',
    'ibs3': 'BND', 'rsi84': 'BND', 'breadth240': 'BND',
    'clv': 'CLV',
    'alpha20': 'ALPHA', 'alpha60': 'ALPHA',
    'beta60': 'BETA',
}

# 乘、除的允許名單：(左, 右) -> 結果
MUL_RULES = {
    ('RET', 'REL'): 'RET',        # 量能加權報酬
    ('GAP', 'REL'): 'GAP',        # 放量確認的偏離
    ('CLV', 'REL'): 'CLV',        # 資金流向 (只有含 clv 的輸入清單用得到)
    ('BETA', 'RET'): 'RET',       # beta × 大盤報酬 -> 依大盤應有的漲幅
}
DIV_RULES = {
    ('RET', 'VOLA'): 'RATIO_S',
    ('ALPHA', 'VOLA'): 'RATIO_S',
    ('GAP', 'VOLA'): 'RATIO_G',
    ('TREND', 'VOLA'): 'RATIO_T',
    ('VOLA', 'VOLA'): 'REL',      # 波動放大或收斂
}

# 標準差會改變種類的情況；其餘聚合保留原種類
STD_RESULT = {'RET': 'VOLA'}

# 純量常數的抽樣範圍 U(lo, hi)；依 2014-2017 池內分位數設定
CONST_RANGE = {
    'RET': (-0.01, 0.01),
    'GAP': (-0.05, 0.05),
    'TREND': (-0.2, 0.3),
    'VOLA': (0.0015, 0.015),
    'REL': (0.3, 2.5),
    'BND': (0.1, 0.9),
    'CLV': (-1.0, 1.0),
    'ALPHA': (-0.005, 0.005),
    'BETA': (0.2, 1.8),
    'RATIO_S': (-1.0, 1.0),
    'RATIO_G': (-5.0, 8.0),
    'RATIO_T': (-30.0, 60.0),
}
# 恆為非負的種類另給常數 0，讓 slope 之類可能為負的量能和 0 比較
ZERO_KINDS = ('VOLA', 'REL', 'BND', 'BETA')

# 百分位表示法 (representation: "percentile")：帶正負號的種類置中為 [-0.5, 0.5]，其餘為 [0, 1]
SIGNED_KINDS = ('RET', 'GAP', 'TREND', 'ALPHA', 'CLV')
PCT_CONST_RANGE = {
    **{k: (-0.5, 0.5) for k in SIGNED_KINDS},
    **{k: (0.0, 1.0) for k in ZERO_KINDS},
    'REL': (0.0, 2.0),            # 兩個波動百分位相除的結果以 1 為中性，上限要超過 1
    'RATIO_S': (-3.0, 3.0),       # 以下依 2014-2017 的 5%~95% 分位數
    'RATIO_G': (-3.0, 4.0),
    'RATIO_T': (-3.0, 8.0),
}


def _make(name):
    cls = type(name, (float,), {})
    cls.__module__ = __name__       # pickle 以「模組.類別名」找回型別
    cls.__qualname__ = name
    globals()[name] = cls
    return cls


VECTOR = {k: _make('V_' + k) for k in FINANCIAL_KINDS + PAPER_KINDS}
SCALAR = {k: _make('S_' + k) for k in FINANCIAL_KINDS + (PAPER_SCALAR,)}
