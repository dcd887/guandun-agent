"""
章注/品目注释检索工具
从结构化章注库中检索相关注释，用于归类判断
"""
import json
import os
from difflib import SequenceMatcher

_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chapter_notes.json")

_chapter_notes = None


def _load():
    global _chapter_notes
    if _chapter_notes is None:
        with open(_DATA_PATH, "r", encoding="utf-8") as f:
            _chapter_notes = json.load(f)
    return _chapter_notes


# ─── 相关性下限（2026-10-15 补，体检 G4）──────────────────────────────
# 旧实现的入选条件是 `score > 0`，而 score 含 `SequenceMatcher(...).ratio() * 5`，
# 该相似度对**任意**输入都恒 >0，于是任何查询都会返回 top_k 条。实测：
#   「量子芯片」→ NOTE-018(0.3) / NOTE-010(0.3)、「反物质引擎」→ 3 条(0.3)、
#   「元宇宙眼镜」→ NOTE-018(0.3) —— 全部是纯相似度噪音，没有任何示例级证据。
# 现口径与 search_classification_decisions / search_hs 同源（结构门槛 + 分值门槛）：
#   ① 结构门槛：必须有一条**示例级**证据 —— 查询与本注释 examples 中某条互为包含，
#      且较短一方长度 >= MIN_NOTE_EVIDENCE_LEN（单字示例不作为证据）；
#   ② 分值门槛：score >= MIN_NOTE_MATCH_SCORE（一条示例级证据记 10 分）。
# 相似度项降级为**排序微调**，不再单独构成入选依据；**允许返回空**。
MIN_NOTE_MATCH_SCORE = 10.0
MIN_NOTE_EVIDENCE_LEN = 2


def _example_evidence(query_lower: str, examples) -> list:
    """结构门槛：返回构成"示例级证据"的示例列表（查询与示例互为包含且长度足够）"""
    evidence = []
    for ex in examples or []:
        ex_lower = str(ex).lower().strip()
        q = query_lower.strip()
        if not ex_lower or not q:
            continue
        if (q in ex_lower or ex_lower in q) and min(len(q), len(ex_lower)) >= MIN_NOTE_EVIDENCE_LEN:
            evidence.append(ex)
    return evidence


def search_chapter_notes(query: str, top_k: int = 3) -> list:
    """
    搜索相关章注/品目注释
    返回按相关度排序的注释列表

    相关性下限（2026-10-15 补）：必须有示例级证据（结构门槛）且 score 达
    MIN_NOTE_MATCH_SCORE（分值门槛），否则不入结果 —— **允许返回空**（空 = 无可引用的
    章注，由上层按"未找到相关章注"回答，不得拿低相似度注释充数）。
    """
    notes = _load()
    query_lower = query.lower()

    scored = []
    for note in notes:
        score = 0
        evidence = []
        # 1. 关键词匹配（rule字段）
        rule_text = note["rule"].lower()
        if any(kw in query_lower for kw in ["不包括", "排除", "优先", "不归"]):
            score += 5
        # 2. 示例匹配
        evidence = _example_evidence(query_lower, note.get("examples", []))
        score += len(evidence) * 10
        for ex in note.get("examples", []):
            ex_lower = str(ex).lower()
            # 部分匹配（同一示例重复计数与旧实现保持一致）
            for word in query_lower.split():
                if word in ex_lower:
                    score += 3
        # 3. 规则文本相似度（仅作排序微调，不再单独构成入选依据）
        sim = SequenceMatcher(None, query_lower, rule_text).ratio()
        score += sim * 5
        # 4. 章节匹配
        if note["chapter"] in query:
            score += 2

        # 相关性下限：结构门槛 + 分值门槛，同时成立才入结果
        if not evidence:
            continue
        if score < MIN_NOTE_MATCH_SCORE:
            continue
        scored.append((score, note))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": n["id"],
            "chapter": n["chapter"],
            "type": n["type"],
            "rule": n["rule"],
            "correct_code": n["correct_code"],
            "wrong_code": n["wrong_code"],
            "examples": n["examples"],
            "basis": n["basis"],
            "score": round(s, 1),
        }
        for s, n in scored[:top_k]
    ]


if __name__ == "__main__":
    # 自测
    for q in ["鸡胗", "石棉帽", "电子保温杯", "光伏焊带", "医用口罩"]:
        print(f"\n查询: {q}")
        results = search_chapter_notes(q)
        for r in results:
            print(f"  [{r['score']}] {r['rule']} → {r['correct_code']}")
