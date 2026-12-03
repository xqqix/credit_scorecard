import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score




# ============================================================
# 第 1 步：读数据
# ============================================================
data = pd.read_csv("D:/python_learning/评分卡·/data/taiwan_credit_default_readable.csv")

# ============================================================
# 第 2 步：行为特征工程  ← B卡核心新增
# 把 18 个原始月份字段，压缩成 8 个有业务含义的风险特征。
#   1. 定义三组列名列表：
pay_cols   = ['pay_0','pay_2','pay_3','pay_4','pay_5','pay_6']
bill_cols  = ['bill_amt1','bill_amt2','bill_amt3','bill_amt4','bill_amt5','bill_amt6']
repay_cols = ['pay_amt1','pay_amt2','pay_amt3','pay_amt4','pay_amt5','pay_amt6']
#   2. 造 4 个还款状态特征（基于 pay_cols）：
data['pay_latest']  =  data['pay_0']
data['pay_avg'] = data[pay_cols].mean(axis=1)
data['pay_max'] =  data[pay_cols].max(axis=1)
data['overdue_cnt'] =  (data[pay_cols] > 0).sum(axis=1)

#   3. 造 2 个账单特征（基于 bill_cols 和 limit_bal）：
data['bill_avg']  = data[bill_cols].mean(axis=1)
data['util_rate'] = data['bill_amt1'] / data['limit_bal']

#   4. 造 2 个还款特征（基于 repay_cols 和 bill_amt1）：
data['repay_avg'] = data[repay_cols].mean(axis=1)
data['repay_rate'] = data['pay_amt1'] / data['bill_amt1'].replace(0, np.nan)
data['repay_rate'] = data['repay_rate'].fillna(0)

#   5. 把 8 个特征 + 人口字段（sex/education/marriage/age/limit_bal）拼成新的建模表
base_cols = ['sex','education','marriage','age','limit_bal']
model_cols = base_cols + ['pay_latest','pay_avg','pay_max','overdue_cnt',
                          'bill_avg','util_rate','repay_avg','repay_rate']

# ============================================================
# 第 3 步：OOT 跨时间切分 + WOE 分箱 + IV 筛选
# ============================================================
# --- 1. OOT 切分（替代随机 train_test_split）---
# 真实风控按"申请/观察日期"切：早期样本做开发集(dev)，近期样本做跨时间验证集(OOT)，
# 检验模型上线后跨时间的区分力是否衰减。
# 本数据集无申请时间戳，按行序近似（前 70% dev / 后 30% OOT）；
# 实际项目换成 data.sort_values('apply_date') 后再切即可。
oot_ratio = 0.3
split_idx = int(len(data) * (1 - oot_ratio))
dev = data.iloc[:split_idx].reset_index(drop=True)
oot = data.iloc[split_idx:].reset_index(drop=True)

x_dev, y_dev = dev[model_cols], dev['default_next_month']
x_oot, y_oot = oot[model_cols], oot['default_next_month']
print('开发样本:', len(dev), ' 违约率:', round(y_dev.mean(), 4))
print('OOT样本 :', len(oot), ' 违约率:', round(y_oot.mean(), 4))

# --- 2. WOE/IV 函数---
def calc_woe_iv(bins, y):
    df = pd.DataFrame({'bin': bins.values, 'y': y.values})
    g = df.groupby('bin')['y'].agg(bad='sum', total='count')
    g['good'] = g['total'] - g['bad']
    g['bad']  = g['bad'] + 0.5
    g['good'] = g['good'] + 0.5
    bad_total  = g['bad'].sum()
    good_total = g['good'].sum()
    g['bad_pct']  = g['bad'] / bad_total
    g['good_pct'] = g['good'] / good_total
    g['woe']     = np.log(g['good_pct'] / g['bad_pct'])
    g['iv_part'] = (g['good_pct'] - g['bad_pct']) * g['woe']
    return g, g['iv_part'].sum()

# --- 3. 连续变量（取值多，要 qcut 分箱）---
# 其余 6 个（sex/education/marriage/pay_latest/pay_max/overdue_cnt）取值少，当类别变量，直接 astype(str)
numeric_cols = ['age', 'limit_bal', 'pay_avg', 'bill_avg',
                'util_rate', 'repay_avg', 'repay_rate']

# --- 4. 在 dev 上算分箱边界 / WOE / IV（OOT 只复用，不参与分箱计算）---
iv_dict, bin_edges, woe_maps = {}, {}, {}

for col in x_dev.columns:
    if col in numeric_cols:
        series = x_dev[col]
        _, edges = pd.qcut(series, q=5, retbins=True, duplicates='drop')
        bin_edges[col] = edges
        bins_dev = pd.cut(series, bins=edges, include_lowest=True).astype(str)
    else:
        bin_edges[col] = None
        bins_dev = x_dev[col].astype(str)

    table, iv = calc_woe_iv(bins_dev, y_dev)
    iv_dict[col] = iv
    woe_maps[col] = dict(zip(table.index, table['woe']))

# --- 5. 筛 IV >= 0.02 ---
selected = [col for col, iv in iv_dict.items() if iv >= 0.02]
print('保留变量:', selected)

# --- 6. 转 WOE（dev / OOT 共用同一把尺子）---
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
# 第 4 步：逻辑回归 + 评分卡转换（在 dev 上训练）
# ============================================================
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

scorecard_b = pd.DataFrame(rows)
scorecard_b.to_csv('data/scorecard_b.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 第 5 步：评估 —— dev 表现 + OOT 衰减对比
# ============================================================
def calc_ks(y, score):
    df = pd.DataFrame({'y': np.asarray(y), 'score': np.asarray(score)})
    df = df.sort_values('score').reset_index(drop=True)
    df['cum_bad']  = (df['y'] == 1).cumsum() / (df['y'] == 1).sum()
    df['cum_good'] = (df['y'] == 0).cumsum() / (df['y'] == 0).sum()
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
# 第 6 步：PSI 稳定性监控  ← 新增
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
psi_table.to_csv('data/psi_b.csv', index=False, encoding='utf-8-sig')
print('\n=== PSI 稳定性（dev vs OOT）===')
print(psi_table.to_string(index=False))
