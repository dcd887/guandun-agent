# 测试说明

## 运行

```bash
pip install -r requirements.txt
python tests/run_all_146.py  # 汇总 4 个数据集，共 146 项检查（无需 API Key）
```

测试通过桩（`Stub` / `FakeProvider`）替代真实模型调用，因此**离线、无 Key 也能跑**；
真实使用才需要 `.env` 里的模型 Key。

## 四个数据集

| 数据集 | 文件 | 检查项 | 测什么 |
|---|---|---:|---|
| dataset-1 | `test_dataset1_hs_retrieval.py` | 50 | HS 编码检索准确性（含口语名→正式品名） |
| dataset-2 | `test_dataset2_adversarial.py` | 47 | 对抗输入：提示注入、越权请求、无依据硬编 |
| dataset-3 | `test_dataset3_audit_rules.py` | 35 | 稽查规则与章注校验 |
| dataset-4 | `test_dataset4_cache_degrade.py` | 14 | 语义缓存命中与多模型降级 |

另有两组历史用例保留：`test_relevance.py`（26 项）、`test_security.py`（35 项），不计入 146。

## 最近一次本地实测（2026-10-22）

```
dataset-1  50/50    dataset-2  47/47
dataset-3  35/35    dataset-4  14/14
TOTAL: 146 checks, 146 passed, 0 failed
```
