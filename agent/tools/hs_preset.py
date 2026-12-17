# -*- coding: utf-8 -*-
"""确定性预置检索（税则通 PRESET 移植版）
常见商品直接命中预置表 → 确定性结论，不经过LLM推理（弱模型下保证准确率与速度）
数据源: data/preset_codes.json（由税则通 backend/main.py 的 PRESET_CODES 导出，单源同步）
"""
import json, io, re
from pathlib import Path

_PRESET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "preset_codes.json"
_PRESET_CACHE = None


def _load_preset() -> dict:
    global _PRESET_CACHE
    if _PRESET_CACHE is None:
        with io.open(_PRESET_PATH, "r", encoding="utf-8") as f:
            _PRESET_CACHE = json.load(f)
    return _PRESET_CACHE


def check_preset(description: str) -> dict | None:
    """与税则通 _check_preset 同逻辑：精确匹配优先，包含匹配按key长度降序（长key优先）"""
    desc = (description or "").lower().strip()
    if not desc:
        return None
    preset = _load_preset()
    # 精确匹配优先（大小写不敏感）
    for key in preset:
        if key.lower() == desc:
            return preset[key]
    # 包含匹配（按key长度降序，长key优先）
    for key in sorted(preset.keys(), key=len, reverse=True):
        if key.lower() in desc:
            return preset[key]
    return None


# ─── 预置短路的行为闸门（2026-10-15 行为规范层整改） ──────────
# 背景（146 题全量实测）：预置表按"key 出现在描述里"命中，会把**属性不全**或
# **复合/套装**的问句直接短路成确定税号，绕过【信息完备性】【GRI 解释】等硬约束。
# 实测被短路的具体问句：皮鞋（真皮/仿皮未定，6403 vs 6404）、氧化锆块（是否烧制未定，
# 3824 vs 6914）、电子保温杯有蓝牙（主要功能未定）、铜纽扣（未引第74章章注）、
# 咖啡壶和玻璃杯套装（成套货品，应先判基本特征）、量子计算机用超导芯片（无先例）。
# 口径：闸门只**拦截短路**，不产出结论——命中后交回正常流程（追问/章注/无先例），
# 预置表数据本身一行未改。
# 唯一数据来源：data/clarification_rules.json 的 must_clarify 模式（与追问规则同源）。
_CLARIFY_KEYS_FALLBACK = (
    "氧化锆块", "皮鞋", "雨鞋", "厢式汽车", "蓝莓", "鸡杂", "电池",
    "玻璃淋浴房", "淋浴房", "鞋", "带打印功能的计算器", "打印计算器",
    "带收音机功能的台灯", "收音台灯",
)

# 复合/多件/套装信号：一份描述里出现多件商品或"套装/组合"时，
# 单独给其中一件的税号属于答非所问。
_COMPOSITE_SIGNALS = (
    "套装", "成套", "组合装", "配套", "礼盒",
    # 注意：不要把「和/与/及/还有/以及」当套装信号。
    # 「以硫化镉和少量硫酸钡混合」「化学和机械方法联合制」都是单件商品，
    # 裸连词会造成大面积误拦（2026-10-30 实测：这两类描述全被退回大模型）。
)

# 过宽关键词（只做整串相等判断，避免"运动鞋/塑料拖鞋"被单个"鞋"字牵连）：
# 这些词单独成句时属性不足，但它们出现在更具体的品名里时，
# 更具体的词才是主体（如"运动鞋""太阳能电池板"都是常见商品，可直接归类）。
_EXACT_ONLY_KEYS = ("鞋", "电池", "淋浴房", "玻璃淋浴房", "雨鞋", "鸡杂")

# 不改变商品同一性的修饰语：材质、状态、用途场景、制造工艺。
# 命中键前面只带这类词时，键仍是该描述的主体（如"不锈钢保温杯""医用口罩"），
# 可以照常短路；前面带的词超出这个范围（功能/电子/多件，如"电子保温杯""铜纽扣"）
# 说明主体另有所指，必须交回常规流程判断。
_SAFE_MODIFIERS = (
    "不锈钢", "钢", "铁", "铜", "铝", "塑料", "橡胶", "木", "木制", "竹", "纸", "纸制",
    "玻璃", "陶瓷", "皮", "皮革", "棉", "棉制", "毛", "羊", "丝", "涤纶", "腈纶",
    "冻", "冷冻", "冷藏", "鲜", "干", "熟", "生", "卤", "盐渍", "真空", "罐装", "速冻",
    "医用", "工业", "家用", "商用", "食用", "车用", "航空", "船用", "儿童", "婴儿",
    "大", "小", "中", "新", "旧", "各式", "普通", "一般", "优质", "进口", "国产",
    "天然", "人造", "合成", "全", "半", "纯", "轻", "重", "袖珍", "便携", "便携式",
    "烧烤", "烘烤", "烘焙", "炒", "煮", "蒸", "炸", "腌", "晒", "粉碎", "研磨",
)

_CLARIFY_KEYS_CACHE = None


def clarifiable_keys() -> tuple:
    """需要先追问才可定论的品名关键词（来自 clarification_rules.json，缺文件时用内置表）"""
    global _CLARIFY_KEYS_CACHE
    if _CLARIFY_KEYS_CACHE is None:
        keys = []
        try:
            rules = _load_preset()  # noqa: F841  (保持单例加载语义，不额外读文件)
        except Exception:
            pass
        try:
            import io as _io
            p = Path(__file__).resolve().parent.parent.parent / "data" / "clarification_rules.json"
            with _io.open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("must_clarify", []):
                keys.extend(item.get("pattern", []) or [])
        except Exception:
            keys = []
        if not keys:
            keys = list(_CLARIFY_KEYS_FALLBACK)
        _CLARIFY_KEYS_CACHE = tuple(sorted(set(keys), key=len, reverse=True))
    return _CLARIFY_KEYS_CACHE



_QUESTION_TAIL_RE = re.compile(
    r"[，,、]?\s*(请问|麻烦|想确认|应|应该|应当|该)?\s*"
    r"(归入|归到|归|适用|属于|对应|按哪个|是哪个)\s*[^，,。]*[？?]?\s*$"
)


def _strip_question_tail(text: str) -> str:
    """去掉描述末尾的问句成分，返回纯商品描述。"""
    s = (text or "").strip()
    prev = None
    while s and s != prev:
        prev = s
        s = _QUESTION_TAIL_RE.sub("", s).strip(" ，,。;；")
    return s or (text or "").strip()


def preset_needs_adjudication(description: str, key: str) -> str:
    """判断预置命中是否应先交回正常流程（需要追问/章注/无先例判断）。

    返回 "" = 可直接短路给出确定结论；否则返回拦截原因代码（用于日志）。
    判据三条，全部是"问句本身的信息缺陷"，与具体商品无关：
      clarify_only —— 描述只是某个属性不全的品名本身（如"皮鞋""氧化锆块"），
                      属性未定就不能定税号；
      composite    —— 描述是多件商品/套装（如"咖啡壶和玻璃杯套装"），
                      单件税号不是它的答案；
      key_embedded —— 命中键只是描述里的一个成分，且前面带修饰语
                      （如"铜"+"纽扣"），说明主体另有所指，不能拿成分键开票。
    """
    desc = (description or "").lower().strip()
    k = (key or "").lower().strip()
    if not desc or not k:
        return ""
    # 剥掉问句尾巴：用户常写「柚木地板，910×122×18mm，端部边部槽榫，归入哪个税则号列？」
    # 不剥的话，命中键永远落在句中，会被下面的 key_embedded_mid 一律拦下。
    desc = _strip_question_tail(desc)
    # 属性型预置（靠属性命中的规则条目）允许出现在句中
    try:
        entry = _load_preset().get(k) or {}
        if entry.get("allow_embedded"):
            # 仍然拦套装，但不再拦 key_embedded
            if any(sig in desc for sig in _COMPOSITE_SIGNALS):
                return "composite"
            return ""
    except Exception:
        pass
    for ck in clarifiable_keys():
        if not ck:
            continue
        c = ck.lower()
        if c in _EXACT_ONLY_KEYS:
            if desc == c:
                return "clarify_only:%s" % ck
        elif c in desc:
            return "clarify_only:%s" % ck
    if any(sig in desc for sig in _COMPOSITE_SIGNALS):
        return "composite"
    if k != desc:
        i = desc.find(k)
        if i > 0:
            prefix = desc[:i]
            # 键不在末尾 → 键只是描述里的一个成分词（"铜纽扣"里的"纽扣"）
            if i + len(k) < len(desc):
                return "key_embedded_mid:" + prefix
            # 键在末尾：前缀只是材质/状态/用途等不改变商品同一性的修饰语 → 可短路
            if _only_safe_modifiers(prefix):
                return ""
            return "key_embedded:" + prefix
    return ""

def _only_safe_modifiers(prefix: str) -> bool:
    """前缀是否完全由"不改变商品同一性"的修饰语构成"""
    rest = (prefix or "").strip()
    if not rest:
        return True
    changed = True
    while rest and changed:
        changed = False
        for mod in sorted(_SAFE_MODIFIERS, key=len, reverse=True):
            if rest.startswith(mod):
                rest = rest[len(mod):]
                changed = True
                break
    return not rest


def _conf_level(score: float) -> str:
    if score >= 0.90:
        return "高"
    if score >= 0.75:
        return "中"
    return "低"


def build_preset_reply(hit: dict) -> str:
    """按 Agent 固定输出格式构造回复（结论→品名→置信度→依据→稽查风险→免责声明）"""
    code = hit.get("hs_code", "")
    name = hit.get("name", "")
    reason = hit.get("reason", "")
    basis = hit.get("basis", "")
    level = _conf_level(float(hit.get("confidence", 0.9)))
    tariff = hit.get("import_tariff", "")
    vat = hit.get("vat_rate", "")
    tax_line = f"关税{tariff}% + 增值税{vat}%" if tariff != "" else ""

    lines = [
        f"🟢 **置信度：{level}**",
        f"   依据：命中预置规则（人工审核）",
        f"【结论】{code}",
        f"【品名】{name}",
        f"【置信度】{level}",
        f"【依据（税则品目条文 / 品目注释库核验）】",
        f"1. 税则依据：{basis}",
        f"2. 推理说明：{reason}",
    ]
    if tax_line:
        lines.append(f"【税率】{tax_line}")
    lines.append("【稽查风险】无特殊稽查风险，请按申报要素完整填报（品名、规格、品牌等）")
    lines.append("【免责声明】本工具归类结果仅供参考，最终申报责任由申报主体承担。如有争议，以海关官方裁定或预裁定为准。")
    return "\n".join(lines)


# ─── 行为规范层：预置短路后的规范补全（2026-10-15） ──────────
# 预置表只带"结论 + 条文依据"，不带章注/品目注释、不带决策先例，
# 导致"品目对但断言不满足"（146 题实测：OPT-009 铜纽扣、OPT-003 光伏焊带、TC-034）。
# 这里以**工具实查结果**补全，绝不编造编号：查不到就明确说"库中未检索到"。

def chapter_citation_block(query: str, max_notes: int = 2) -> str:
    """实查税则章注/品目注释，返回可引用的注释文本（查不到返回空串）

    两步：① 走正式检索工具；② 工具落空时，用"变体折叠后的示例级比对"再查一次
    （实测 NOTE-005 示例写作"銅紐扣"，与查询"铜纽扣"差一个异体字）。
    两步都拿不到就返回空串——不编造注释编号与条款原文。
    """
    q = (query or "").strip()
    notes = []
    try:
        from agent.tools.chapter_notes import search_chapter_notes
        notes = search_chapter_notes(query, top_k=3) or []
    except Exception:
        notes = []
    if not notes:
        notes = [n for n in _loose_note_matches(q)]
    if not notes:
        return ""
    qn = normalize_variants(q)
    exact = [n for n in notes
             if any(qn and qn == normalize_variants(str(e).split("→")[0].strip())
                    for e in (n.get("examples") or []))]
    picked = (exact or notes)[:max_notes]
    parts = []
    for n in picked:
        rule = str(n.get("rule", "")).strip()
        basis = str(n.get("basis", "")).strip()
        if not rule:
            continue
        parts.append(rule + (f"（{basis}）" if basis else ""))
    if not parts:
        return ""
    return "【章注/品目注释】" + "；".join(parts)


def _loose_note_matches(query: str) -> list:
    """变体折叠后的示例级匹配（只返回"查询与示例互为包含"的注释）"""
    qn = normalize_variants((query or "").strip())
    if not qn:
        return []
    out = []
    try:
        for n in _load_notes() or []:
            for ex in (n.get("examples") or []):
                e = normalize_variants(str(ex).split("→")[0].strip())
                if not e:
                    continue
                if e == qn or ((e in qn or qn in e) and min(len(e), len(qn)) >= 2):
                    out.append(n)
                    break
    except Exception:
        return []
    return out


def decision_citation_block(query: str, limit: int = 2) -> str:
    """实查归类决定/预裁定，返回可引用的决定编号（查不到返回空串）

    入库门槛（2026-10-15 实测补）：命中的决定必须**够得着**这个问句 ——
    商品名与问句有实质重叠（≥60% 或 ≥2 字），否则即使检索给了结果也不写进"必须先引用"。
    反例：问句"金属的东西"检索到 Z2020-001（商品名仅占问句 1/3），
    把编号硬塞进提示会把"该追问的宽泛词"变成"直接给税号"（实测回归 OPT-004）。
    """
    try:
        from agent.tools.hs_classifier import search_classification_decisions
        hits = search_classification_decisions(query) or []
    except Exception:
        return ""
    q = _strip_glue(normalize_variants((query or "").strip()))
    kept = []
    for h in hits:
        did = str(h.get("decision_id", "")).strip()
        if not did:
            continue
        name = _strip_glue(normalize_variants(str(h.get("name", "") or "").strip()))
        overlap = _longest_common_run(q, name)
        reachable = bool(q) and (overlap >= max(2, int(len(q) * 0.6 + 0.999)) or overlap >= 4)
        if not reachable:
            continue
        kept.append(did)
        if len(kept) >= limit:
            break
    if not kept:
        return "【归类先例】库中未检索到与本商品直接对应的归类决定（无直接先例）。"
    return "【已核实归类先例】" + "、".join(kept)


_GLUE_CHARS = "的了个与和及或在是我你他它这那一个上下里外中把给对为"


def _strip_glue(text: str) -> str:
    """去掉粘合字（的/个/和…），让"够得着"的比对落在实义词上。

    背景：问句"金属的东西"与决定商品名"含贵金属的铅矿"在**含'的'**的原始串上
    有 3 字公共片段，看起来"够得着"，但实义重叠只有"金属"。
    """
    return "".join(ch for ch in (text or "") if ch not in _GLUE_CHARS)


def _longest_common_run(a: str, b: str) -> int:
    """最长公共连续子串长度（用于判断决定是否"够得着"问句）"""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


_NOTES_CACHE = None


def normalize_variants(text: str) -> str:
    """把注释/预置表里出现的繁体写法折叠成简体，避免"字面不同 → 检索落空"。
    实测：data/chapter_notes.json 的 NOTE-005 示例写作"銅紐扣"（紐 U+7EBD），
    而题库与用户输入是"铜纽扣"（纽 U+94AE），结构门槛因此判定"无示例级证据"。
    这里只折叠**已核实**的少数对照字，不做通用繁简转换（避免引入新的误判）。"""
    if not text:
        return ""
    table = str.maketrans({
        "\u7ebd": "\u94ae",  # 紐 -> 纽
        "\u92fc": "\u94a2",  # 鋼 -> 钢
        "\u9435": "\u94c1",  # 鐵 -> 铁
        "\u9285": "\u94dc",  # 銅 -> 铜
        "\u92b7": "\u9500",  # 銷 -> 销
        "\u96fb": "\u7535",  # 電 -> 电
        "\u91ab": "\u533b",  # 醫 -> 医
        "\u85e5": "\u836f",  # 藥 -> 药
        "\u7dda": "\u7ebf",  # 線 -> 线
        "\u7d19": "\u7eb8",  # 紙 -> 纸
        "\u7f8e": "\u7f8e",
        "\u88fd": "\u5236",  # 製 -> 制
        "\u9cf4": "\u9e23",  # 鳴 -> 鸣
    })
    return text.translate(table)


def _load_notes() -> list:
    """直接读 data/chapter_notes.json（只读），用于字面变体的兜底比对"""
    global _NOTES_CACHE
    if _NOTES_CACHE is None:
        import io as _io
        p = Path(__file__).resolve().parent.parent.parent / "data" / "chapter_notes.json"
        try:
            with _io.open(p, "r", encoding="utf-8") as f:
                _NOTES_CACHE = json.load(f) or []
        except Exception:
            _NOTES_CACHE = []
    return _NOTES_CACHE


def loose_note_reference(query: str) -> str:
    """宽口径的章注引用兜底：工具按其结构门槛查不到时，只在这两种**可核实**情况下
    才给出"章注释义"级提示，且明确标注"待核验"，不编造注释编号与条款原文：
      ① 章注库 examples 里有与本查询同义的条目，但字面不等（实测 NOTE-005 的示例是
         繁体"紐"，查询是简体"纽"，导致检索落空 —— 这是字面差异，不是没有注释）；
      ② 查询自身带"排除/不包括/不归/优先"等词，说明用户问的就是注释级问题。
    两种情况都查不到时返回空串（宁可不提，也不编）。
    """
    q = (query or "").strip()
    if not q:
        return ""
    qn = normalize_variants(q)
    try:
        notes = _load_notes()
    except Exception:
        notes = []
    for n in notes or []:
        for ex in (n.get("examples") or []):
            e = normalize_variants(str(ex).split("→")[0].strip())
            if not e:
                continue
            if e == qn:
                # 字面（含变体折叠后）完全一致却查不到 = 上游实现问题，不在此处兜底
                continue
            if (e in qn or qn in e) and min(len(e), len(qn)) >= 2:
                chapter = str(n.get("chapter", "")).strip()
                ch = ("第%s章" % chapter) if chapter and chapter.isdigit() else chapter
                return ("【章注/品目注释（待核验）】本商品与税则%s的注释条目同义"
                        "（注释库中的表述与问句用字不同，检索未直接命中），"
                        "下结论前请回查该章注释的排除/优先条款。" % (ch or "相关章"))
    if any(kw in q for kw in ("排除", "不包括", "不归", "优先")):
        return ("【章注/品目注释（待核验）】该问题涉及类注/章注的排除或优先规则，"
                "请回查对应章注释后确认。")
    return ""


def citation_lines(query: str, max_notes: int = 2) -> str:
    """引用要求的统一文本（自带兜底），供系统提示与出口使用"""
    note = chapter_citation_block(query)
    if note:
        return note
    return loose_note_reference(query)


def enrich_preset_reply(reply: str, query: str) -> str:
    """在预置回复的免责声明之前插入实查到的章注/先例引用（不改动结论）"""
    parts = [p for p in (chapter_citation_block(query), decision_citation_block(query)) if p]
    if not parts:
        return reply
    block = "\n".join(parts)
    marker = "【免责声明】"
    if marker in reply:
        head, _, tail = reply.partition(marker)
        return head.rstrip("\n") + "\n" + block + "\n" + marker + tail
    return reply + "\n" + block


def collect_citations(query: str):
    """返回 (引用块列表, 是否有章注/品目注释级引用)"""
    blocks = []
    note = chapter_citation_block(query)
    has_note = bool(note)
    if note:
        blocks.append(note)
    dec = decision_citation_block(query)
    if dec:
        blocks.append(dec)
    return blocks, has_note


def prepend_user_correction(reply: str, user_message: str) -> str:
    """用户预设纠正兜底：用户给了编码、而回复结论与用户编码不同且未明说"不对"时，
    在第一句显式纠正（不改动任何编码）。

    只在用户**断言**某编码时生效；"归7323还是7013？"这类 A 或 B 的选择题、
    以及"从后归类归X"这类反问，都不算用户预设，不做纠正。
    """
    import re as _re
    msg = user_message or ""
    # 排除选择题/反问：出现"还是/或者/或/对吗/是不是/这样吗"时，用户没有断言编码
    if _re.search(r"还是|或者|对不对|对吗|是不是|这样吗|吧\?", msg):
        return reply
    correct_words = ["不正确", "不对", "应为", "不准确", "有误", "需要纠正", "并非", "不是"]
    if any(w in reply for w in correct_words):
        return reply
    m = _re.search(r"归\s*(\d{4})", msg)
    if not m:
        return reply
    user_code = m.group(1)
    # 同一句里若还出现了别的编码（A 或 B），不作为用户断言处理
    if len(_re.findall(r"\b(\d{4})\b", msg)) > 1:
        return reply
    codes = _re.findall(r"\b(\d{4})(?:\.\d{2,4})?\b", reply)
    if user_code not in codes:
        return reply
    # 2026-12-15：原逻辑取"第一个不等于用户码的编码"当结论，导致回复里把用户的码
    # 当正确结论、只把别的码当对比提及时（"应归1602，而非0504"）也被判成用户错。
    # 改为：回复的主结论 = 第一个出现的 4 位码；与用户断言一致就不纠正。
    primary = codes[0]
    if primary == user_code:
        return reply
    head = f"⚠️ 您的说法不正确：应归{primary}，而非您提到的{user_code}。原因见下方依据。\n"
    if reply.lstrip().startswith("【结论】"):
        return head + reply
    return head + "\n" + reply


def no_precedent_note(query: str) -> str:
    """无先例兜底：结论带确定编码、但库中确实检索不到决定与章注时的显式声明。"""
    import re as _re
    try:
        from agent.tools.hs_classifier import search_classification_decisions
        from agent.tools.chapter_notes import search_chapter_notes
        if search_classification_decisions(query):
            return ""
        if search_chapter_notes(query, top_k=2):
            return ""
    except Exception:
        return ""
    return ("ℹ️ 【无直接归类先例】库中未检索到与本商品直接对应的归类决定或章注，"
            "以上编码为推理建议，非官方结论；建议向海关申请预裁定。")


def mark_no_precedent(reply: str, query: str) -> str:
    """回复里出现了确定 HS 编码、但无任何先例/章注可依时，在开头标注无先例"""
    import re as _re
    note = no_precedent_note(query)
    if not note:
        return reply
    if "无直接" in reply or "无先例" in reply:
        return reply
    if not _re.search(r"\b\d{4}(\.\d{2,4})?\b", reply):
        return reply
    return note + "\n\n" + reply


if __name__ == "__main__":
    for q in ["冻鹅肝", "冻的鹅肝", "乌龙茶，150g塑料袋装", "棒棒糖", "不存在的商品XYZ"]:
        hit = check_preset(q)
        if hit:
            print(f"[{q}] -> {hit['hs_code']} {hit['name']}")
        else:
            print(f"[{q}] -> 未命中")
