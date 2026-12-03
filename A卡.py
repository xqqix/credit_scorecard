# -*- coding: utf-8 -*-
"""
A 卡建模 - 申请评分卡（Application Scorecard）
含 OOT 跨时间验证 + PSI 稳定性监控
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# ============================================================
# 第 1 步：读数据，认识数据
data = pd.read_csv("D:/python_learning/评分卡·/data/german_credit_readable.csv")
#   target_default：1 坏客户，0 好客户
# ============================================================

# ============================================================
# 第 2 步：OOT 跨时间切分（替代随机 train_test_split）
# 真实风控按"申请日期"切：早期样本做开发集(dev)，近期样本做跨时间验证集(OOT)，
# 检验模型上线后跨时间区分力是否衰减。
# 本数据集无申请时间戳，按行序近似（前 70% dev / 后 30% OOT）；
# 实际项目换成 data.sort_values('apply_date') 后再切即可。
# ============================================================
x = data.drop('target_default', axis=1)
y = data['target_default']

oot_ratio = 0.3
split_idx = int(len(data) * (1 - oot_ratio))
dev = data.iloc[:split_idx].reset_index(drop=True)
oot = data.iloc[split_idx:].reset_index(drop=True)

x_dev, y_dev = dev.drop('target_default', axis=1), dev['target_default']
x_oot, y_oot = oot.drop('target_default', axis=1), oot['target_default']
print('开发样本:', len(dev), ' 坏客户率:', round(y_dev.mean(), 4))
print('OOT样本 :', len(oot), ' 坏客户率:', round(y_oot.mean(), 4))

# ============================================================
# 第 3 步：写分箱 + WOE 函数
def calc_woe_iv(bins, y):
    # 第1步：拼表（bins 和 y 都是 Series，取 .values 对齐）
    df = pd.DataFrame({'bin': bins.values, 'y': y.values})

    # 第2步：按箱统计。坏人数 = y求和(1就是坏)，总数 = 计数
    g = df.groupby('bin')['y'].agg(bad='sum', total='count')

    # 第3步：好人数 = 总数 - 坏人数；再各加 0.5 平滑
    g['good'] = g['total'] - g['bad']
    g['bad'] = g['bad'] + 0.5
    g['good'] = g['good'] + 0.5

    # 第4步：分母是"全部坏/全部好"的总数（不是总样本数）
    bad_total = g['bad'].sum()
    good_total = g['good'].sum()
    g['bad_pct'] = g['bad'] / bad_total
    g['good_pct'] = g['good'] / good_total

    # 第5步：WOE 和 IV
    g['woe'] = np.log(g['good_pct'] / g['bad_pct'])
    g['iv_part'] = (g['good_pct'] - g['bad_pct']) * g['woe']
    iv = g['iv_part'].sum()

    return g, iv

# ============================================================
# 第 4 步：分箱、算 IV、筛变量、转 WOE（在 dev 上做尺子，OOT 复用）
numeric_cols = ['duration_months', 'credit_amount', 'age']

# 三个字典：把每变量算出的"尺子"存起来，OOT 要复用
iv_dict = {}       # 变量名 → IV
bin_edges = {}     # 变量名 → 分箱边界（连续变量才有）
woe_maps = {}      # 变量名 → {箱: WOE} 字典

# 阶段1：对每个变量，在 dev 上做尺子、算 IV
for col in x_dev.columns:
    if col in numeric_cols:
        # 连续变量：qcut 算边界 → cut 切箱
        series = x_dev[col]
        _, edges = pd.qcut(series, q=5, retbins=True, duplicates='drop')
        bin_edges[col] = edges
        bins_dev = pd.cut(series, bins=edges, include_lowest=True).astype(str)
    else:
        # 类别变量：本身就是箱，直接转字符串
        bin_edges[col] = None
        bins_dev = x_dev[col].astype(str)

    table, iv = calc_woe_iv(bins_dev, y_dev)
    iv_dict[col] = iv
    woe_maps[col] = dict(zip(table.index, table['woe']))

# 阶段2：筛出 IV >= 0.02 的变量
selected = [col for col, iv in iv_dict.items() if iv >= 0.02]
print('保留变量:', selected)

# 阶段3：把原始数据换成 WOE 值（dev / OOT 共用上面的尺子）
def to_woe(x):
    out = pd.DataFrame(index=x.index)
    for col in selected:
        if bin_edges[col] is not None:
            bins = pd.cut(x[col], bins=bin_edges[col], include_lowest=True).astype(str)
        else:
            bins = x[col].astype(str)
        out[col] = bins.map(woe_maps[col]).fillna(0.0)
    return out

x_dev_woe = to_woe(x_dev)
x_oot_woe = to_woe(x_oot)

# ============================================================
# 第 5 步：训练逻辑回归，转评分卡（在 dev 上训练）
estimator = LogisticRegression()
estimator.fit(x_dev_woe, y_dev)

PDO = 20
B = PDO / np.log(2)
A = 600 + B * np.log(1/20)
intercept = estimator.intercept_[0]
base_score = A - B * intercept
print('基准分:', round(base_score, 2))

rows = []
for i, col in enumerate(selected):
    for bin_name, woe in woe_maps[col].items():
        points = -B * estimator.coef_[0][i] * woe
        rows.append({'变量': col, '箱': bin_name, 'WOE': round(woe, 4), '分值': round(points, 2)})

scorecard = pd.DataFrame(rows)
scorecard.to_csv('data/scorecard.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 第 6 步：评估 —— dev 表现 + OOT 衰减对比
def calc_ks(y, score):
    # 1. 拼表并按分数排序
    df = pd.DataFrame({'y': np.asarray(y), 'score': np.asarray(score)})
    df = df.sort_values('score').reset_index(drop=True)
    # 2. 累计占比：cumsum 除以各自总数
    df['cum_bad'] = (df['y'] == 1).cumsum() / (df['y'] == 1).sum()
    df['cum_good'] = (df['y'] == 0).cumsum() / (df['y'] == 0).sum()
    # 3. 最大差距
    return (df['cum_bad'] - df['cum_good']).abs().max()

dev_score = A - B * estimator.decision_function(x_dev_woe)
oot_score = A - B * estimator.decision_function(x_oot_woe)

print('\n=== 模型区分力（dev vs OOT）===')
print('KS  开发集:', round(calc_ks(y_dev, dev_score), 4), ' | OOT:', round(calc_ks(y_oot, oot_score), 4))
print('AUC 开发集:', round(roc_auc_score(y_dev, -dev_score), 4), ' | OOT:', round(roc_auc_score(y_oot, -oot_score), 4))

# OOT 评分分层
oot_df = pd.DataFrame({'score': oot_score, 'y': np.asarray(y_oot)})
oot_df['档位'] = pd.qcut(oot_df['score'], 5, labels=[1, 2, 3, 4, 5])
tier = oot_df.groupby('档位', observed=True)['y'].agg(人数='count', 坏客户数='sum', 坏客户率='mean')
print('\n=== OOT 评分分层 ===')
print(tier)

# ============================================================
# 第 7 步：PSI 稳定性监控  ← 新增
# 检验特征 / 模型分数在 dev 与 OOT 之间的分布偏移。
# 判定标准：PSI < 0.1 稳定；0.1~0.25 轻微偏移需关注；> 0.25 不稳定。
# ============================================================
def calc_psi(dev_series, oot_series, is_numeric=True, n_bins=10):
    """以 dev 为基准分布，计算 oot 相对 dev 的 PSI。"""
    if is_numeric:
        _, edges = pd.qcut(dev_series, q=n_bins, retbins=True, duplicates='drop')
        edges = edges.astype(float)
        edges[0] = -np.inf
        edges[-1] = np.inf
        dev_bin = pd.cut(dev_series, bins=edges)
        oot_bin = pd.cut(oot_series, bins=edges)
    else:
        dev_bin = dev_series.astype(str)
        oot_bin = oot_series.astype(str)

    dev_pct = dev_bin.value_counts(normalize=True)
    oot_pct = oot_bin.value_counts(normalize=True).reindex(dev_pct.index).fillna(0)

    eps = 1e-4
    dev_pct = (dev_pct + eps) / (dev_pct + eps).sum()
    oot_pct = (oot_pct + eps) / (oot_pct + eps).sum()
    return float(((oot_pct - dev_pct) * np.log(oot_pct / dev_pct)).sum())

def psi_label(psi):
    if psi < 0.1:  return '稳定'
    if psi < 0.25: return '轻微偏移'
    return '不稳定'

# 各入选特征 PSI（原始值）
psi_rows = []
for col in selected:
    is_num = col in numeric_cols
    psi = calc_psi(x_dev[col], x_oot[col], is_numeric=is_num)
    psi_rows.append({'特征': col, 'PSI': round(psi, 4), '稳定性': psi_label(psi)})

# 模型分数 PSI
score_psi = calc_psi(pd.Series(dev_score), pd.Series(oot_score), is_numeric=True)
psi_rows.append({'特征': '模型分数', 'PSI': round(score_psi, 4), '稳定性': psi_label(score_psi)})

psi_table = pd.DataFrame(psi_rows)
psi_table.to_csv('data/psi_a.csv', index=False, encoding='utf-8-sig')
print('\n=== PSI 稳定性（dev vs OOT）===')
print(psi_table.to_string(index=False))
