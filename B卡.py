import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score




data = pd.read_csv("D:/python_learning/评分卡·/data/taiwan_credit_default_readable.csv")
# print(data.head())
# print(data.info())
# print(data.default_next_month.value_counts())
# print(data['pay_0'].value_counts())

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
# print(data[['pay_latest','pay_avg','pay_max','overdue_cnt']].head())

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
x = data[model_cols]
y = data['default_next_month']
# print(x.shape)
# ============================================================
# ============================================================
# 第 3 步：切分 + WOE 分箱 + IV 筛选
# ============================================================

# --- 1. 切分---
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42, stratify=y)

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

# --- 4. 三个字典 + 循环算 IV ---
iv_dict, bin_edges, woe_maps = {}, {}, {}

for col in x_train.columns:
    if col in numeric_cols:
        series = x_train[col]
        _, edges = pd.qcut(series, q=5, retbins=True, duplicates='drop')
        bin_edges[col] = edges
        bins_train = pd.cut(series, bins=edges, include_lowest=True).astype(str)
    else:
        bin_edges[col] = None
        bins_train = x_train[col].astype(str)

    table, iv = calc_woe_iv(bins_train, y_train)
    iv_dict[col] = iv
    woe_maps[col] = dict(zip(table.index, table['woe']))
    # print('%-14s IV = %.4f' % (col, iv))

# --- 5. 筛 IV >= 0.02 ---
selected = [col for col, iv in iv_dict.items() if iv >= 0.02]
# print('\n保留的变量:', selected)

# --- 6. 转 WOE（训练/测试共用同一把尺子）---
def to_woe(x):
    out = pd.DataFrame(index=x.index)
    for col in selected:
        if bin_edges[col] is not None:
            bins = pd.cut(x[col], bins=bin_edges[col], include_lowest=True).astype(str)
        else:
            bins = x[col].astype(str)
        out[col] = bins.map(woe_maps[col]).fillna(0.0)
    return out

x_train_woe = to_woe(x_train)
x_test_woe  = to_woe(x_test)
# print('\nx_train_woe:', x_train_woe.shape)

# ============================================================
# 第 5 步：逻辑回归 + 评分卡转换
# ============================================================
estimator = LogisticRegression()
estimator.fit(x_train_woe, y_train)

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
# print(scorecard_b.head(20))

# ============================================================
# 第 6 步：评估效果（KS / AUC / 评分分层）
# ============================================================
train_score = A - B * estimator.decision_function(x_train_woe)
test_score  = A - B * estimator.decision_function(x_test_woe)

def calc_ks(y, score):
    df = pd.DataFrame({'y': np.asarray(y), 'score': np.asarray(score)})
    df = df.sort_values('score').reset_index(drop=True)
    df['cum_bad']  = (df['y'] == 1).cumsum() / (df['y'] == 1).sum()
    df['cum_good'] = (df['y'] == 0).cumsum() / (df['y'] == 0).sum()
    return (df['cum_bad'] - df['cum_good']).abs().max()

print('KS 训练集:', round(calc_ks(y_train, train_score), 4))
print('KS 测试集:', round(calc_ks(y_test, test_score), 4))
print('AUC 训练集:', round(roc_auc_score(y_train, -train_score), 4))
print('AUC 测试集:', round(roc_auc_score(y_test, -test_score), 4))

test_df = pd.DataFrame({'score': test_score, 'y': np.asarray(y_test)})
test_df['档位'] = pd.qcut(test_df['score'], 5, labels=[1, 2, 3, 4, 5])
tier = test_df.groupby('档位', observed=True)['y'].agg(人数='count', 坏客户数='sum', 坏客户率='mean')
print(tier)
