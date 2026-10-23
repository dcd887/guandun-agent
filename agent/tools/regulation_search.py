"""
法规查询工具 — 基于稽查眼法规库的关键词搜索
"""
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"

with open(DATA_DIR / "regulations.json", "r", encoding="utf-8") as f:
    REGULATIONS: list[dict] = json.load(f)


def _normalize(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


def search_regulations(query: str, top_k: int = 5) -> list[dict]:
    """搜索法规，返回Top K结果"""
    query_norm = _normalize(query)
    if not query_norm:
        return []

    results = []
    for reg in REGULATIONS:
        # 搜索字段：法规名称、令号、条款、主题、条款摘要
        search_text = " ".join([
            reg.get("lawName", ""),
            reg.get("orderNo", ""),
            reg.get("article", ""),
            reg.get("topic", ""),
            reg.get("text", ""),
        ])
        search_norm = _normalize(search_text)

        if query_norm in search_norm:
            score = 100.0
        else:
            # 模糊匹配
            from difflib import SequenceMatcher
            sim = SequenceMatcher(None, query_norm, search_norm).ratio()
            if sim < 0.2:
                continue
            score = sim * 60

        results.append({
            "regId": reg["regId"],
            "lawName": reg.get("lawName", ""),
            "orderNo": reg.get("orderNo", ""),
            "article": reg.get("article", ""),
            "topic": reg.get("topic", ""),
            "text": reg.get("text", ""),
            "sourceUrl": reg.get("sourceUrl", ""),
            "validStatus": reg.get("validStatus", ""),
            "score": round(score, 2),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def get_regulation_by_id(reg_id: str) -> dict | None:
    """根据regId获取法规详情"""
    for reg in REGULATIONS:
        if reg["regId"] == reg_id:
            return reg
    return None


def list_all_regulations() -> list[dict]:
    """列出所有法规（简版）"""
    return [
        {
            "regId": r["regId"],
            "lawName": r.get("lawName", ""),
            "orderNo": r.get("orderNo", ""),
            "article": r.get("article", ""),
            "topic": r.get("topic", ""),
            "validStatus": r.get("validStatus", ""),
        }
        for r in REGULATIONS
    ]


if __name__ == "__main__":
    # 自测
    for q in ["完税价格", "稽查条例", "归类", "原产地"]:
        results = search_regulations(q, top_k=3)
        print(f"\n=== {q} ===")
        for r in results:
            print(f"  {r['lawName']} {r['article']} (分数:{r['score']})")
