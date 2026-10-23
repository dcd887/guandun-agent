"""
原产地规则查询工具
支持：非优惠原产地规则、自贸协定列表、产品特定原产地规则查询
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "origin_rules"

# 加载数据
with open(DATA_DIR / "non_preferential.json", "r", encoding="utf-8") as f:
    NON_PREFERENTIAL = json.load(f)

with open(DATA_DIR / "agreements.json", "r", encoding="utf-8") as f:
    AGREEMENTS_DATA = json.load(f)

AGREEMENTS = {a["id"]: a for a in AGREEMENTS_DATA["agreements"]}


def get_non_preferential_rules() -> dict:
    """获取非优惠原产地规则"""
    return {
        "title": NON_PREFERENTIAL["title"],
        "effective_date": NON_PREFERENTIAL["effective_date"],
        "legal_basis": NON_PREFERENTIAL["legal_basis"],
        "description": NON_PREFERENTIAL["description"],
        "完全获得标准": NON_PREFERENTIAL["rules"]["完全获得标准"]["items"],
        "实质性改变标准": NON_PREFERENTIAL["rules"]["实质性改变标准"]["standards"],
        "特殊规定": NON_PREFERENTIAL["special_provisions"],
    }


def list_agreements() -> list[dict]:
    """列出所有自贸协定"""
    return [
        {
            "id": a["id"],
            "name": a["name"],
            "short_name": a["short_name"],
            "members": a["members"],
            "effective_date": a["effective_date"],
            "status": a["status"],
            "rvc_threshold": a["rvc_threshold"],
            "certificate": a["certificate"],
        }
        for a in AGREEMENTS_DATA["agreements"]
    ]


def get_agreement_detail(agreement_id: str) -> dict | None:
    """获取指定自贸协定详情"""
    return AGREEMENTS.get(agreement_id)


def search_origin_rules(hs_code: str, agreement_id: str | None = None) -> dict:
    """
    查询指定HS编码的原产地规则
    Args:
        hs_code: HS编码（8位或4位）
        agreement_id: 自贸协定ID（可选，如rcep、china_asean等）
    Returns:
        原产地规则信息
    """
    result = {
        "hs_code": hs_code,
        "non_preferential": {
            "rule": "实质性改变标准",
            "description": "两个以上国家参与生产的货物，以最后完成实质性改变的国家为原产地",
            "standards": [
                "税则归类改变标准（4位数级税目归类变化）",
                "制造/加工工序标准（主要制造加工工序）",
                "从价百分比标准（增值比例）",
            ],
            "priority": "税则归类改变 > 制造/加工工序 > 从价百分比",
        },
        "agreements": [],
    }

    # 如果指定了协定，返回该协定的规则
    if agreement_id:
        agreement = AGREEMENTS.get(agreement_id)
        if agreement:
            result["agreements"].append({
                "id": agreement["id"],
                "name": agreement["name"],
                "origin_rules_type": agreement["origin_rules_type"],
                "rvc_threshold": agreement["rvc_threshold"],
                "cumulation": agreement["cumulation"],
                "certificate": agreement["certificate"],
                "psr_note": "产品特定原产地规则(PSR)需查询该协定的具体PSR表，当前知识库暂未收录完整PSR数据，建议查询海关总署原产地管理专栏",
            })
    else:
        # 返回所有协定的概览
        for a in AGREEMENTS_DATA["agreements"]:
            result["agreements"].append({
                "id": a["id"],
                "name": a["short_name"],
                "rvc_threshold": a["rvc_threshold"],
                "certificate": a["certificate"],
            })

    return result


def get_origin_guidance(hs_code: str, export_country: str) -> dict:
    """
    获取出口到指定国家的原产地规则指引
    Args:
        hs_code: HS编码
        export_country: 出口目标国家
    Returns:
        原产地规则指引
    """
    # 匹配国家所属的协定
    country_agreements = []
    for a in AGREEMENTS_DATA["agreements"]:
        if any(export_country in member for member in a["members"]):
            country_agreements.append(a)

    result = {
        "hs_code": hs_code,
        "export_country": export_country,
        "applicable_agreements": [
            {
                "name": a["name"],
                "short_name": a["short_name"],
                "rvc_threshold": a["rvc_threshold"],
                "certificate": a["certificate"],
                "cumulation": a["cumulation"],
            }
            for a in country_agreements
        ],
        "general_guidance": [
            "1. 确认货物是否符合完全获得标准",
            "2. 如涉及多国生产，确认最后实质性改变国家",
            "3. 检查是否满足目标协定的产品特定原产地规则(PSR)",
            "4. 计算区域价值成分(RVC)是否达到阈值",
            "5. 确认是否符合直接运输规则",
            "6. 准备相应的原产地证书",
        ],
        "note": "完整的产品特定原产地规则(PSR)表数据量较大，当前版本暂未收录。建议通过海关总署原产地管理专栏或中国自由贸易区服务网查询具体PSR。",
    }

    return result


if __name__ == "__main__":
    # 测试
    print("=== 非优惠原产地规则 ===")
    rules = get_non_preferential_rules()
    print(f"标题: {rules['title']}")
    print(f"完全获得标准: {len(rules['完全获得标准'])}项")
    print(f"实质性改变标准: {len(rules['实质性改变标准'])}个")

    print("\n=== 自贸协定列表 ===")
    agreements = list_agreements()
    print(f"共{len(agreements)}个生效协定")
    for a in agreements[:5]:
        print(f"  {a['short_name']}: {a['effective_date']}生效, RVC={a['rvc_threshold']}")

    print("\n=== 原产地规则查询（8471.3090笔记本电脑）===")
    result = search_origin_rules("8471.3090", "rcep")
    print(f"HS编码: {result['hs_code']}")
    print(f"协定: {result['agreements'][0]['name'] if result['agreements'] else '无'}")
    print(f"RVC阈值: {result['agreements'][0]['rvc_threshold'] if result['agreements'] else 'N/A'}")

    print("\n=== 出口指引（出口到日本）===")
    guidance = get_origin_guidance("8471.3090", "日本")
    print(f"适用协定: {[a['short_name'] for a in guidance['applicable_agreements']]}")
