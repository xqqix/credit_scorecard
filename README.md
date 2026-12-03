# 信用评分卡建模项目（A卡 + B卡）

一个从零实现的信用评分卡项目，包含两张卡：

- **A卡（申请评分卡 / Application Scorecard）**：贷前审批场景，用申请时点的人口与财务特征评估客户违约风险。基于 UCI 德国信贷数据集。
- **B卡（行为评分卡 / Behavior Scorecard）**：贷中管理场景，用客户历史还款、账单、还款额等行为特征评估违约风险。基于台湾信用卡违约数据集。

两张卡均完整走通 **WOE 分箱 → IV 筛选 → 逻辑回归 → 分数转换 → KS/AUC 评估** 的标准风控建模流程。

---

## A卡 vs B卡

| 维度 | A卡（申请评分） | B卡（行为评分） |
|---|---|---|
| 应用环节 | 贷前审批 | 贷中管理 |
| 特征来源 | 申请时点的人口/财务信息 | 历史还款、账单、还款额等行为数据 |
| 数据量 | 小（申请表字段） | 大（多个月份时序字段） |
| 核心难点 | 特征少，区分度有限 | 原始字段多，需压缩成有业务含义的特征 |
| 数据集 | UCI 德国信贷（1000 条） | 台湾信用卡违约（30000 条） |

---

## 项目结构

```
.
├── A卡.py              # 申请评分卡建模脚本
├── B卡.py              # 行为评分卡建模脚本
├── README.md           # 本文件
├── .gitignore
└── data/
    ├── german_credit.csv                  # A卡原始数据（UCI，1000 条）
    ├── german_credit_readable.csv         # A卡可读列名版（建模用）
    ├── scorecard.csv                      # A卡产出的评分卡表
    ├── taiwan_credit_default.csv          # B卡原始数据（已 gitignore，不开源）
    ├── taiwan_credit_default_readable.csv # B卡建模用（已 gitignore，不开源）
    └── scorecard_b.csv                    # B卡产出的评分卡表
```

> 注：B 卡原始数据集（`taiwan_credit_default*.csv`）及超大文件 `creditcard.csv` 已在 `.gitignore` 中忽略，不纳入版本库。

---

## 快速开始

```bash
pip install pandas numpy scikit-learn
python A卡.py   # 运行 A 卡建模
python B卡.py   # 运行 B 卡建模
```

脚本会打印各步骤结果，并在 `data/` 下分别生成 `scorecard.csv`（A卡）和 `scorecard_b.csv`（B卡）。

---

## A卡：申请评分卡

### 建模流程

| 步骤 | 内容 | 关键点 |
|---|---|---|
| 1. 读数据 | 加载德国信贷数据 | 1000 条，20 个特征，好坏标签 |
| 2. 切分 | 训练/测试 7:3 | `stratify=y` 保持好坏比例一致 |
| 3. WOE 函数 | `calc_woe_iv()` | 按箱统计好坏占比，加 0.5 平滑 |
| 4. 分箱与筛选 | 连续变量 qcut 分箱，类别变量直接编码 | **分箱边界和 WOE 只在训练集计算**，测试集复用 |
| 5. 评分转换 | 逻辑回归系数 → 每箱分值 | `score = A − B × ln(odds)`，PDO=20 |
| 6. 评估 | KS / AUC / 评分分层 | 分数越高越安全（注意 AUC 方向） |

### 模型效果

| 指标 | 训练集 | 测试集 |
|---|---|---|
| KS | 0.5231 | 0.5079 |
| AUC | 0.8238 | 0.7984 |

评分分层（测试集按分数分 5 档）坏客户率单调递减：

| 档位 | 1（最低分） | 2 | 3 | 4 | 5（最高分） |
|---|---|---|---|---|---|
| 坏客户率 | 65.0% | 45.0% | 20.0% | 13.3% | 6.7% |

### 数据来源

UCI Machine Learning Repository — [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)

原始数据 class=2（坏客户）已转换为 `target_default=1`，class=1 → 0。

---

## B卡：行为评分卡

### 核心思路

B 卡的关键在**行为特征工程**：原始数据含 6 个月的还款状态（pay_0~pay_6）、账单金额（bill_amt1~6）、还款金额（pay_amt1~6），共 18 个时序字段。脚本把这 18 个字段压缩成 8 个有业务含义的风险特征：

| 类别 | 特征 | 含义 | 计算方式 |
|---|---|---|---|
| 还款状态 | `pay_latest` | 最近一期还款状态 | `pay_0` |
| 还款状态 | `pay_avg` | 平均还款状态 | pay_cols 均值 |
| 还款状态 | `pay_max` | 最大逾期等级 | pay_cols 最大值 |
| 还款状态 | `overdue_cnt` | 逾期月数 | `(pay_cols > 0).sum()` |
| 账单 | `bill_avg` | 平均账单金额 | bill_cols 均值 |
| 账单 | `util_rate` | 额度使用率 | `bill_amt1 / limit_bal` |
| 还款 | `repay_avg` | 平均还款金额 | repay_cols 均值 |
| 还款 | `repay_rate` | 还款率 | `pay_amt1 / bill_amt1` |

再拼接 5 个人口字段（sex/education/marriage/age/limit_bal），组成 13 维建模特征表。

### 建模流程

| 步骤 | 内容 | 关键点 |
|---|---|---|
| 1. 读数据 | 加载台湾信用卡违约数据 | 30000 条，24 个字段 |
| 2. 行为特征工程 | 18 个月份字段 → 8 个行为特征 | B卡核心：业务可解释的风险特征 |
| 3. 切分 | 训练/测试 7:3 | `stratify=y` 保持违约比例一致 |
| 4. WOE 分箱 + IV 筛选 | 连续变量 qcut 5 箱，类别变量直接编码 | IV ≥ 0.02 保留；训练集算 WOE，测试集复用 |
| 5. 评分转换 | 逻辑回归系数 → 每箱分值 | PDO=20，基准分 600 |
| 6. 评估 | KS / AUC / 评分分层 | 分数越高越安全 |

### 模型效果

基准分：549.73

| 指标 | 训练集 | 测试集 |
|---|---|---|
| KS | 0.4193 | 0.4050 |
| AUC | 0.7735 | 0.7610 |

评分分层（测试集按分数分 5 档）坏客户率单调递减：

| 档位 | 1（最低分） | 2 | 3 | 4 | 5（最高分） |
|---|---|---|---|---|---|
| 人数 | 1813 | 1788 | 1805 | 1809 | 1785 |
| 坏客户率 | 54.55% | 22.48% | 15.24% | 11.00% | 7.06% |

### 数据来源

UCI Machine Learning Repository — [Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

台湾某银行 2005 年 4–9 月信用卡客户数据，30000 条，目标变量 `default_next_month`（下个月是否违约）。

---

## 核心概念

- **WOE（Weight of Evidence）**：`ln(该箱好客户占比 / 该箱坏客户占比)`，正值表示该箱好人多、安全。
- **IV（Information Value）**：各箱 `(好占比 − 坏占比) × WOE` 之和，衡量变量整体的区分能力，本项目的筛选阈值是 0.02。
- **评分卡转换**：把逻辑回归的线性系数拆成每个分箱的分值，最终得分 = 基准分 + 各特征所在箱的分值之和。业务人员无需懂模型也能解释"这个人为什么多少分"。
- **PDO（Points to Double the Odds）**：违约翻倍所需的分数变化，本项目取 20，即 odds 翻倍分数降 20 分。

---

## 适用场景

适合入门信用风控建模，理解评分卡从数据到分数的完整链路，以及 A卡（申请评分）与 B卡（行为评分）在特征工程上的差异。生产环境需要考虑更多因素（特征稳定性 PSI 监控、跨时间验证、拒绝推断、分箱迁移等）。

## License

MIT
