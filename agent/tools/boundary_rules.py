"""
边界规则查询工具
用于处理容易混淆的归类边界情况，如05章vs02章、9617vs8516等
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"

with open(DATA_DIR / "boundary_rules.json", "r", encoding="utf-8") as f:
    BOUNDARY_RULES: list[dict] = json.load(f)


def _normalize(text: str) -> str:
    """标准化文本用于匹配"""
    return text.strip().lower().replace(" ", "")


def search_boundary_rules(query: str) -> list[dict]:
    """
    搜索边界规则
    返回匹配的规则列表，按匹配度排序

    【已知限制 — 2026-10-14 标注，未修改匹配逻辑】
    匹配仍为朴素的子串包含（`kw in query or query in kw`）：
      · 单个关键词命中即 +2 分，不回看长度与上下文；
      · "短串被长串包含"也算命中（如查询"鞋"会被含"鞋"的长关键词命中）；
      · 调用方 match_relevant_rules() 会把前 3 条注入 system prompt 并标注"必须遵守"。
    因此存在"把无关边界规则塞进提示词"的风险。改造方向（未实施，见体检 P3-7）：
    加最小词长 + 互斥词过滤 + 要求商品名级匹配。当前缓解：注入条数上限 3 条。
    """
    query_norm = _normalize(query)
    results = []

    for rule in BOUNDARY_RULES:
        score = 0
        # 关键词匹配
        for kw in rule.get("keywords", []):
            kw_norm = _normalize(kw)
            if kw_norm in query_norm or query_norm in kw_norm:
                score += 2
        # 正确例子中的商品名匹配
        for ex in rule.get("correct_examples", []):
            ex_norm = _normalize(ex.get("商品", ""))
            if ex_norm and (ex_norm in query_norm or query_norm in ex_norm):
                score += 3
        # 主题匹配
        topic_norm = _normalize(rule.get("topic", ""))
        if any(w in query_norm for w in topic_norm.split("vs")):
            score += 1

        if score > 0:
            results.append({
                "topic": rule["topic"],
                "rule": rule["rule"],
                "correct_examples": rule["correct_examples"],
                "wrong_pattern": rule.get("wrong_pattern", ""),
                "_score": score,
            })

    # 按匹配度排序
    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        del r["_score"]

    return results[:3]


def get_all_rules() -> list[dict]:
    """获取所有边界规则"""
    return BOUNDARY_RULES


if __name__ == "__main__":
    # 自测
    for q in ["鸡胗", "冻鸡爪", "卤鸡胗", "电子保温杯", "鸭脖", "保温杯"]:
        hits = search_boundary_rules(q)
        print(f"\n=== {q} ===")
        for h in hits:
            print(f"  [{h['topic']}] {h['rule'][:80]}...")
