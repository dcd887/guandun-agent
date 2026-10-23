# -*- coding: utf-8 -*-
"""回归用例：检索相关性下限（2026-10-14 整改）。

运行：在项目根目录执行  python tests/test_relevance.py
不依赖任何外部 API Key（纯本地检索）。
用例来源：关盾Agent体检.md §3 P3-1 的实测反例 + 44 个真实商品名的广度扫描结论。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools.hs_classifier import (  # noqa: E402
    MIN_DECISION_MATCH_SCORE,
    MIN_DECISION_MATCH_SCORE_STRICT,
    search_classification_decisions,
)

PASS = []
FAIL = []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))


# ── 1. 体检反例必须返回空（旧实现在这些查询上都返回了 3~5 条不相关内容）──
print("1) 反例：不得返回弱相关'先例'")
for q in ["量子芯片", "月球土壤", "三体人偶手办", "反重力推进器零件", "暗物质储存瓶"]:
    r = search_classification_decisions(q)
    check("%s -> 空结果" % q, r == [], "得到 %d 条: %s" % (len(r), [x["decision_id"] for x in r]))

# ── 2. 正常商品名不得误伤（主库确有对应记录的商品）──
print("2) 正例：主库有对应记录时仍能命中")
CASES = {
    "智能手机": "多功能智能手机",
    "女式长袖T恤": "女式长袖T恤",
    "一次性塑料制化妆品容器": "一次性塑料制化妆品容器",
    "啤酒": "精酿啤酒",
    "不锈钢保温杯": "不锈钢",
}
for q, expect_sub in CASES.items():
    r = search_classification_decisions(q)
    hit = any(expect_sub in x["name"] for x in r)
    check("%s -> 命中含'%s'" % (q, expect_sub), hit,
          "top=%s" % (r[0]["name"][:24] if r else "(空)"))
    check("%s -> 结果数<=5" % q, len(r) <= 5, "n=%d" % len(r))

# ── 3. 主库确实没有对应记录时允许返回空（这是设计意图，不是故障）──
print("3) 覆盖空洞：允许返回空（口径 = 无直接先例）")
for q in ["小轿车", "深海鱼油", "雨伞", "钢琴"]:
    r = search_classification_decisions(q)
    check("%s -> 空（主库无对应决定）" % q, r == [], "n=%d" % len(r))

# ── 4. 无关结果率为 0：任何返回项都必须与查询至少有 2-gram 交集 ──
print("4) 无关结果率：返回项必须与查询有 2-gram 交集")


def grams(t):
    import re
    x = re.sub(r"[\s\W_]+", "", t.lower())
    return {x[i:i + 2] for i in range(max(0, len(x) - 1))}


UNRELATED = 0
TOTAL = 0
for q in (list(CASES) + ["口红", "笔记本电脑", "无人机", "绿茶", "瓷砖", "玩具", "家具", "手表"]):
    for x in search_classification_decisions(q):
        TOTAL += 1
        if not (grams(q) & grams(x["name"])):
            UNRELATED += 1
            print("     无关: %s -> %s" % (q, x["name"][:30]))
check("无关结果数为 0", UNRELATED == 0, "共 %d 条结果，无关 %d 条" % (TOTAL, UNRELATED))

# ── 5. 阈值必须是可被证伪的具体数字 ──
print("5) 阈值口径")
check("MIN_DECISION_MATCH_SCORE 已设具体值", MIN_DECISION_MATCH_SCORE == 1.5,
      "= %s" % MIN_DECISION_MATCH_SCORE)
check("收紧档位严格大于基础档位", MIN_DECISION_MATCH_SCORE_STRICT > MIN_DECISION_MATCH_SCORE,
      "strict=%s base=%s" % (MIN_DECISION_MATCH_SCORE_STRICT, MIN_DECISION_MATCH_SCORE))

# ── 6. 冲突组必须被标注并降权 ──
print("6) 依据冲突组标注")
CONFLICT_CASES = [("浮动结构体", "W2018-66", "W2018-67"), ("数控装置", "Z2020-002", "Z2020-003")]
for q, id1, id2 in CONFLICT_CASES:
    r = search_classification_decisions(q)
    ids = [x["decision_id"] for x in r]
    check("%s -> 两条冲突记录都在" % q, id1 in ids and id2 in ids, "ids=%s" % ids)
    check("%s -> 带上冲突标注" % q,
          all(x.get("conflict_group_ids") for x in r if x["decision_id"] in (id1, id2)),
          "")

print("")
print("=" * 60)
print("PASS %d / FAIL %d" % (len(PASS), len(FAIL)))
if FAIL:
    print("失败用例:")
    for f in FAIL:
        print("  -", f)
sys.exit(1 if FAIL else 0)
