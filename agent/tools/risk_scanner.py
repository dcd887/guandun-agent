"""
稽查风险扫描工具 — 确定性规则引擎
从稽查眼engine.js迁移，纯函数，同样输入永远同样输出
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"

with open(DATA_DIR / "dimensions.json", "r", encoding="utf-8") as f:
    DIMENSIONS: list[dict] = json.load(f)

with open(DATA_DIR / "rules.json", "r", encoding="utf-8") as f:
    RULES: list[dict] = json.load(f)

with open(DATA_DIR / "regulations.json", "r", encoding="utf-8") as f:
    REGULATIONS: list[dict] = json.load(f)

with open(DATA_DIR / "questions.json", "r", encoding="utf-8") as f:
    QUESTIONS: list[dict] = json.load(f)

DIM_MAP: dict[str, dict] = {d["key"]: d for d in DIMENSIONS}
RULE_MAP: dict[str, dict] = {r["id"]: r for r in RULES}
REG_MAP: dict[str, dict] = {r["regId"]: r for r in REGULATIONS}

LEVEL = {
    "RED": "red",
    "YELLOW": "yellow",
    "BLUE": "blue",
    "GREEN": "green",
}


def _uniq(arr: list) -> list:
    return list(dict.fromkeys(arr))


def get_questions(mode: str = "full") -> list[dict]:
    """获取题目列表，quick=快速版(15题)，full=完整版(33题)"""
    if mode == "quick":
        return [q for q in QUESTIONS if q.get("mode") in ("both", "quick")]
    return QUESTIONS


def covered_rule_ids(question_list: list[dict]) -> list[str]:
    """计算某套题目覆盖到的全部规则id（作为满分基准）"""
    ids = []
    for q in question_list:
        for o in q.get("options", []):
            ids.extend(o.get("trigger", []))
    return _uniq(ids)


def evaluate(answers: dict[str, int], mode: str = "full") -> dict:
    """
    核心评估函数
    answers: {questionId: optionIndex}
    mode: 'quick' or 'full'
    """
    qlist = get_questions(mode)
    covered = covered_rule_ids(qlist)

    # 1) 由答案收集命中规则
    hit_ids = []
    answered_count = 0
    for q in qlist:
        idx = answers.get(q["id"])
        if idx is None or idx == "":
            continue
        answered_count += 1
        opt = q["options"][idx] if idx < len(q["options"]) else None
        if opt and opt.get("trigger"):
            hit_ids.extend(opt["trigger"])
    hit_set = _uniq(hit_ids)

    # 2) 按维度归集
    dims = []
    for d in DIMENSIONS:
        dim_covered = [rid for rid in covered if RULE_MAP.get(rid, {}).get("dim") == d["key"]]
        dim_hit = [rid for rid in hit_set if RULE_MAP.get(rid, {}).get("dim") == d["key"]]
        score = sum(RULE_MAP[rid]["weight"] for rid in dim_hit)
        max_score = sum(RULE_MAP[rid]["weight"] for rid in dim_covered)

        if any(RULE_MAP[rid]["weight"] == 3 for rid in dim_hit):
            level = LEVEL["RED"]
        elif any(RULE_MAP[rid]["weight"] == 2 for rid in dim_hit):
            level = LEVEL["YELLOW"]
        elif dim_hit:
            level = LEVEL["BLUE"]
        else:
            level = LEVEL["GREEN"]

        dims.append({
            "key": d["key"],
            "name": d["name"],
            "short": d.get("short", ""),
            "color": d.get("color", "#999"),
            "desc": d.get("desc", ""),
            "score": score,
            "maxScore": max_score,
            "level": level,
            "hitCount": len(dim_hit),
            "hitIds": dim_hit,
        })

    # 3) 总分与百分制
    total_score = sum(RULE_MAP[rid]["weight"] for rid in hit_set)
    max_total = sum(RULE_MAP[rid]["weight"] for rid in covered)
    percentage = round((total_score / max_total) * 100) if max_total > 0 else 0

    # 4) 总体等级
    red_dim_count = sum(1 for d in dims if d["level"] == LEVEL["RED"])
    high_rule_count = sum(1 for rid in hit_set if RULE_MAP[rid]["weight"] == 3)
    if red_dim_count >= 2 or high_rule_count >= 3:
        overall = "high"
    elif red_dim_count == 1 or (max_total > 0 and total_score / max_total >= 0.25):
        overall = "mid"
    else:
        overall = "low"

    # 5) 命中规则详情
    dim_order = [d["key"] for d in DIMENSIONS]
    hits = []
    for rid in hit_set:
        r = RULE_MAP.get(rid)
        if not r:
            continue
        reg = REG_MAP.get(r["basis"])
        hits.append({
            **r,
            "dimName": DIM_MAP.get(r["dim"], {}).get("name", r["dim"]),
            "dimColor": DIM_MAP.get(r["dim"], {}).get("color", "#999"),
            "regulation": {
                "lawName": reg["lawName"],
                "orderNo": reg.get("orderNo", ""),
                "article": reg.get("article", ""),
                "sourceUrl": reg.get("sourceUrl", ""),
                "validStatus": reg.get("validStatus", ""),
            } if reg else None,
        })
    hits.sort(key=lambda x: (dim_order.index(x["dim"]) if x["dim"] in dim_order else 99, -x["weight"]))

    return {
        "mode": mode,
        "answeredCount": answered_count,
        "questionCount": len(qlist),
        "totalScore": total_score,
        "maxTotal": max_total,
        "percentage": percentage,
        "overallLevel": overall,
        "dimensions": dims,
        "hitIds": hit_set,
        "hits": hits,
        "cleanDims": [d["name"] for d in dims if d["level"] == LEVEL["GREEN"]],
    }


def quick_scan_from_keywords(keywords: list[str]) -> dict:
    """
    基于关键词的快速风险扫描（不需要用户答题）
    用户描述业务场景，Agent提取关键词后调用此函数
    """
    # 关键词到规则的映射（简化版）
    keyword_rules = {
        # A 价格申报
        "低价": ["A1"],
        "价格低": ["A1"],
        "关联公司": ["A2"],
        "母子公司": ["A2"],
        "特殊关系": ["A2"],
        "特许权": ["A3"],
        "商标费": ["A3"],
        "专利费": ["A3"],
        "佣金": ["A4"],
        "包装费": ["A4"],
        "转售": ["A5"],
        "运费": ["A6"],
        "保险费": ["A6"],
        "固定价": ["A7"],
        "整数价": ["A7"],
        # B 商品归类
        "高税低报": ["B1"],
        "归类错误": ["B1", "B2"],
        "归类争议": ["B1", "B2"],
        "归类": ["B2"],
        "散件": ["B3"],
        "拆分": ["B3"],
        "组装": ["B3"],
        "混合物": ["B5"],
        "预裁定": ["B6"],
        # C 原产地
        "协定税率": ["C1"],
        "原产地证": ["C1"],
        "虚假原产地": ["C1", "C2"],
        "原产地造假": ["C1", "C2"],
        "实质性改变": ["C2"],
        "直接运输": ["C4"],
        "中转": ["C4"],
        # D 加工贸易
        "单耗": ["D1"],
        "虚报损耗": ["D1"],
        "保税": ["D2"],
        "账实不符": ["D2"],
        "加工贸易": ["D1"],
        "内销": ["D3"],
        "擅自处置": ["D3"],
        "核销": ["D4"],
        # E 减免税
        "减免税": ["E1"],
        "监管年限": ["E2"],
        "转让": ["E2"],
        # F 贸易管制与申报规范
        "许可证": ["F1"],
        "证件": ["F1"],
        "单单相符": ["F2"],
        "申报要素": ["F2"],
        "单货相符": ["F3"],
        "单证不符": ["F3"],
        "骗税": ["F3", "G1"],
        "虚假贸易": ["F3", "G1"],
        # G 企业信用与内控
        "信用": ["G1", "G2"],
        "失信": ["G1"],
        "内控": ["G2"],
        "行政处罚": ["G2"],
        "补税": ["G2"],
        "培训": ["G3"],
    }

    hit_ids = []
    for kw in keywords:
        kw_norm = kw.strip().lower()
        for key, rules in keyword_rules.items():
            if key in kw_norm:
                hit_ids.extend(rules)

    hit_set = _uniq(hit_ids)
    if not hit_set:
        return {
            "overallLevel": "low",
            "percentage": 0,
            "hits": [],
            "message": "未识别到明显风险关键词，建议使用完整问卷进行详细自查。",
        }

    # 构造answers模拟（直接用命中规则评估）
    all_covered = covered_rule_ids(get_questions("full"))
    total_score = sum(RULE_MAP[rid]["weight"] for rid in hit_set if rid in RULE_MAP)
    max_total = sum(RULE_MAP[rid]["weight"] for rid in all_covered if rid in RULE_MAP)
    percentage = round((total_score / max_total) * 100) if max_total > 0 else 0

    high_count = sum(1 for rid in hit_set if RULE_MAP.get(rid, {}).get("weight") == 3)
    overall = "high" if high_count >= 2 else ("mid" if high_count >= 1 or percentage >= 25 else "low")

    hits = []
    for rid in hit_set:
        r = RULE_MAP.get(rid)
        if r:
            reg = REG_MAP.get(r["basis"])
            hits.append({
                "id": r["id"],
                "title": r["title"],
                "weight": r["weight"],
                "advice": r.get("advice", ""),
                "dimName": DIM_MAP.get(r["dim"], {}).get("name", r["dim"]),
                "regulation": reg["lawName"] if reg else "",
            })

    return {
        "overallLevel": overall,
        "percentage": percentage,
        "hitCount": len(hits),
        "hits": hits,
        "message": f"基于关键词识别到{len(hits)}个潜在风险点，建议使用完整问卷确认。",
    }


OVERALL_TEXT = {
    "high": {"label": "高风险", "color": "#EA6668", "tip": "命中多项高风险情形，建议在进出口前完成整改，必要时依法主动披露。"},
    "mid": {"label": "中风险", "color": "#F0A93E", "tip": "存在需要关注的合规薄弱点，建议逐项核实并完善内控。"},
    "low": {"label": "低风险", "color": "#5BBF8A", "tip": "本次自查未发现明显高风险情形，请继续保持规范申报与单证管理。"},
}

DISCLAIMER = "本结果依据现行公开法规与内置风险规则做确定性匹配，仅供企业内部合规自查参考，不构成法律意见，不替代海关正式稽查与认定，具体以主管海关意见为准。"


if __name__ == "__main__":
    # 自测：关键词扫描
    result = quick_scan_from_keywords(["低价进口", "关联公司", "特许权使用费"])
    print(f"总体: {result['overallLevel']} ({result['percentage']}分)")
    print(f"命中: {result['hitCount']}个风险点")
    for h in result["hits"]:
        print(f"  [{h['dimName']}] {h['title']} (权重{h['weight']})")
