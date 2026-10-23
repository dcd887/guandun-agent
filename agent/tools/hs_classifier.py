"""
归类搜索工具 — 基于2026年进出口税则
从hs-code-mcp-server迁移，不依赖mcp库
"""
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"

with open(DATA_DIR / "hs_codes_full.json", "r", encoding="utf-8") as f:
    HS_CODES: list[dict] = json.load(f)

with open(DATA_DIR / "hs4_descriptions.json", "r", encoding="utf-8") as f:
    HS4_DESCRIPTIONS: dict[str, str] = json.load(f)

# 加载出口退税率（2026B版文库）
with open(DATA_DIR / "export_tax_rates.json", "r", encoding="utf-8") as f:
    EXPORT_TAX_RATES: dict[str, dict] = json.load(f)

# 加载商品归类决定（2018-2025，536条）
with open(DATA_DIR / "classification_decisions.json", "r", encoding="utf-8") as f:
    _cd_data = json.load(f)
    CLASSIFICATION_DECISIONS: list[dict] = _cd_data.get("decisions", _cd_data if isinstance(_cd_data, list) else [])

# 加载规范申报要素
with open(DATA_DIR / "declaration_elements.json", "r", encoding="utf-8") as f:
    DECLARATION_ELEMENTS: dict[str, dict] = json.load(f)

HS_CODE_INDEX: dict[str, dict] = {item["hs_code"]: item for item in HS_CODES}

# ─── 主体词→章映射表 ──────────────────────────────────────
SUBJECT_TO_CHAPTER = {
    # 活动物
    '牛': '01', '猪': '01', '羊': '01', '鸡': '01', '鸭': '01', '鹅': '01', '马': '01', '珍珠鸡': '01',
    # 肉及杂碎
    '牛肉': '02', '猪肉': '02', '羊肉': '02', '鸡肉': '02', '鸭肉': '02', '鹅肉': '02', '猪蹄筋': '02', '牛肚': '02',
    # 水产
    '鱼': '03', '三文鱼': '03', '鳕鱼': '03', '黑线鳕': '03', '虾': '03', '蟹': '03', '大闸蟹': '03', '醉蟹': '03',
    '海蜇': '03', '鲍鱼': '03', '鱿鱼': '03', '扇贝': '03', '海参': '03',
    # 乳品蛋品
    '牛奶': '04', '鲜牛奶': '04', '奶粉': '04', '酸奶': '04', '黄油': '04', '奶酪': '04', '鸡蛋': '04', '咸鸭蛋': '04', '蜂蜜': '04',
    # 其他动物产品
    '猪鬃': '05', '马毛': '05', '鸡胗': '05', '骨粉': '05',
    # 蔬菜
    '土豆': '07', '马铃薯': '07', '番茄': '07', '胡萝卜': '07', '洋葱': '07', '大蒜': '07', '蘑菇': '07', '洋蘑菇': '07',
    # 水果
    '苹果': '08', '香蕉': '08', '橙子': '08', '葡萄': '08', '草莓': '08', '桃子': '08', '葡萄干': '08', '核桃仁': '08',
    # 咖啡茶
    '咖啡': '09', '绿茶': '09', '红茶': '09', '茶叶': '09',
    # 谷物
    '大米': '10', '小麦': '10', '水稻': '10',
    # 面粉
    '面粉': '11',
    # 油籽
    '大豆': '12', '花生': '12', '葵花籽': '12',
    # 油脂
    '豆油': '15', '花生油': '15', '橄榄油': '15', '猪油': '15',
    # 肉制品
    '香肠': '16', '火腿': '16',
    # 糖
    '白糖': '17', '红糖': '17',
    # 可可
    '巧克力': '18',
    # 烘焙
    '饼干': '19', '面包': '19', '方便面': '19', '婴儿配方奶粉': '19',
    # 蔬菜水果制品
    '腌黄瓜': '20', '番茄酱': '20', '水果罐头': '20',
    # 杂项食品
    '味精': '21', '酱油': '21',
    # 饮料酒
    '醋': '22', '啤酒': '22', '白酒': '22', '矿泉水': '22', '葡萄酒': '22', '红酒': '22',
    
    # 烟草
    '香烟': '24',
    # 化工
    '食盐': '25', '水泥': '25', '煤炭': '27', '汽油': '27', '柴油': '27', '硫酸': '28', '盐酸': '28', '烧碱': '28',
    '杀虫剂': '38', '农药': '38', '灭蚊剂': '38',
    # 塑料橡胶
    '塑料': '39', '橡胶': '40', '轮胎': '40',
    # 皮革
    '牛皮': '41', '羊皮': '41', '皮鞋': '64', '皮包': '42',
    # 木材
    '原木': '44', '木板': '44', '木家具': '94', '竹制品': '44',
    # 纸
    '纸': '48', '纸箱': '48', '书籍': '49', '报纸': '49',
    # 纺织
    '棉花': '52', '棉布': '52', '丝绸': '50', '羊毛': '51', '毛衣': '61', 'T恤': '61', '牛仔裤': '62',
    '衬衫': '62', '连衣裙': '62', '围巾': '62', '手套': '61', '袜子': '61', '紧身胸衣': '62',
    # 鞋帽
    '运动鞋': '64', '拖鞋': '64', '帽子': '65', '雨伞': '66',
    # 建材
    '地毯': '57', '瓷砖': '69', '玻璃': '70', '玻璃杯': '70',
    # 珠宝
    '黄金': '71', '钻石': '71', '珠宝首饰': '71',
    # 金属
    '钢铁': '72', '铜': '74', '铝': '76', '不锈钢': '73', '铁钉': '73', '钢丝': '72', '铜线': '74', '铝板': '76',
    '餐叉': '82', '保温杯': '96',
    # 机械
    '发动机': '84', '水泵': '84', '机床': '84', '空调': '84', '冰箱': '84', '洗衣机': '84',
    '打印机': '84', '复印机': '84',
    
    # 电子
    '电视机': '85', '手机': '85', '电脑': '85', '笔记本电脑': '84', '照相机': '85', '相机': '85',
    
    # 运输设备
    '无人机': '88', '汽车': '87', '卡车': '87', '摩托车': '87', '自行车': '87', '飞机': '88', '船舶': '89',
    
    # 仪器
    '眼镜': '90', '医疗仪器': '90', '手表': '91', '钟表': '91', '钢琴': '92', '枪支': '93',
    
    # 家具玩具
    '家具': '94', '床垫': '94', '灯具': '94', '玩具': '95', '游戏': '95',
    
    # 日化用品
    '化妆品': '33', '香水': '33', '面膜': '33',
    
    # 箱包
    '背包': '42', '箱包': '42',
    
    # 杂项
    '笔': '96', '铅笔': '96', '圆珠笔': '96', '牙刷': '96', '肥皂盒': '39',
    '尿不湿': '96',
}

# ─── 工艺词→品目映射表 ──────────────────────────────────────
PROCESS_TO_HEADING = {
    # 水产
    '鲜': '0302', '冷': '0302', '冰鲜': '0302', '冻': '0303', '冷冻': '0303',
    '片': '0304', '鱼片': '0304', '鱼肉': '0304',
    '盐腌': '0305', '盐渍': '0305', '晒干': '0305', '风干': '0305', '熏': '0305',
    '醉': '0306', '糟': '0306',
    # 肉
    '干': '0210', '盐腌': '0210', '熏': '0210',
    # 加工食品
    '水煮': '1604/2003', '蒸': '1604', '烤': '1604', '卤': '1601', '酱': '1601', '罐头': '2002/2008',
}

# ─── 形态词→品目映射表 ──────────────────────────────────────
FORM_TO_HEADING = {
    '片': '0304', '鱼片': '0304', '肉': '0304',
    '整条': 'whole', '整只': 'whole', '去壳': 'shelled',
}

# ─── 精确预置表 ──────────────────────────────────────
# 确定性预置表（单源：由税则通 backend/main.py 的 PRESET_CODES 导出为 data/preset_codes.json）
PRECISE_PRESET: dict = json.load(open(DATA_DIR / "preset_codes.json", "r", encoding="utf-8"))


def _normalize(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


# ─── 检索相关性下限（2026-10-14 整改）──────────────────────
# 背景：旧实现为 `if score > 0`，任何单字/双字巧合命中都会入结果，
# 实测反例："量子芯片" 命中 "组织芯片/硅光芯片"、"月球土壤" 命中 "硅球/土壤保健品精华素"。
# 口径：两条独立门槛同时成立才入结果 —
#   ① 结构门槛 _is_relevant_decision_match：必须有**名称级**证据（完整包含关系、
#      长度≥3 的连续公共片段，或含拉丁/数字的 2 字片段如"T恤"）。
#      纯汉字的单个 2 字片段（"芯片""土壤""推进"）不作为证据。
#   ② 分值门槛 _decision_min_score：在 1956 条主库上标定。
#      无名称级长片段（只靠"T恤"这类拉丁 2 字片段）时收紧为 2.0，
#      有名称级片段时降到 1.5 —— 该档位不可能被噪音凑出（见 tests/）。
MIN_DECISION_MATCH_SCORE = 1.5

# 无名称级长片段时的收紧分值（防止两个 2 字碎片凑出低分噪音）
MIN_DECISION_MATCH_SCORE_STRICT = 2.0

# 向量兜底的最低余弦相似度。注意：该阈值为保守兜底值，
# 需在具备 DASHSCOPE_API_KEY 的环境下用真实 query 向量复标定。
MIN_DECISION_VECTOR_SIM = 0.70

# 依据冲突组降权系数（体检 P2-10 / data/classification_decisions.json 的 conflicts 字段）：
# 同 HS + 同商品名 + 同公告号但 decision_basis 实质冲突的记录（实测 2 组：
# 8907.90 浮动结构体 W2018-66/67；8537.1019 数控装置 Z2020-002/003）。
# 本工具不对冲突做取舍，仅降权 + 在结果里标注，由使用者回查原公告。
_CONFLICT_PENALTY = 0.6

# 内容停用字：仅用于判断某个 n-gram 是否值得作为证据，
# 不再用它切碎再重组（旧实现因此产生"能手"这类跨词伪 bigram）
_DECISION_STOP = set("的用了和与及或在是有我你他她它这那一个上下里外中")
_LATIN_OR_DIGIT = re.compile(r"[a-z0-9]")


def _content_ngrams(text: str, n: int) -> set:
    """取规范化文本的连续 n-gram，剔除含停用字的片段"""
    t = _normalize(text)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))
            if not any(c in _DECISION_STOP for c in t[i:i + n])}


def _longest_common_piece(a: str, b: str) -> int:
    """最长公共子串长度（无间隔、有顺序，作为'名称证据'的度量）"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def _decision_relevance(query_norm: str, name_norm: str, text_norm: str) -> tuple:
    """
    计算一条归类决定与查询的相关度分值（上限 10）。
    返回 (score, detail)，detail 供测试与排查使用。
    """
    if not query_norm:
        return 0.0, {"reason": "empty_query"}

    name_contain = query_norm in name_norm or (len(name_norm) >= 4 and name_norm in query_norm)
    text_contain = query_norm in text_norm
    lcs = _longest_common_piece(query_norm, name_norm)
    name_bigrams = sum(1 for k in _content_ngrams(query_norm, 2) if k in name_norm)
    name_trigrams = sum(1 for k in _content_ngrams(query_norm, 3) if k in name_norm)
    # 含拉丁/数字的 2 字片段（"T恤""4G"）稀有度远高于纯汉字 2 字片段，可单独作为证据
    latin_bigram = any(
        k in name_norm and _LATIN_OR_DIGIT.search(k)
        for k in _content_ngrams(query_norm, 2)
    )

    score = 0.0
    if name_contain:
        score += 6.0
    if text_contain:
        score += 2.0
    if lcs >= 3:
        score += 3.0
    elif lcs == 2:
        # 两字公共片段只有在查询本身很短时才有一点分量（如"啤酒"）
        score += min(1.0, len(query_norm) / 4.0)
    if latin_bigram:
        # 含拉丁/数字的 2 字片段（"T恤"、"4G"）本身即强证据，给足分值
        score += 1.0
    score += min(name_bigrams, 4) * 0.5
    score += min(name_trigrams, 3) * 2.0

    detail = {
        "name_contain": name_contain,
        "text_contain": text_contain,
        "lcs": lcs,
        "name_bigrams": name_bigrams,
        "name_trigrams": name_trigrams,
        "latin_bigram": latin_bigram,
    }
    return round(min(score, 10.0), 2), detail


def _is_relevant_decision_match(detail: dict) -> bool:
    """结构门槛：必须有产品名级证据，纯汉字的单个 2 字片段不算证据"""
    return bool(
        detail.get("name_contain")
        or detail.get("lcs", 0) >= 3
        or detail.get("name_trigrams", 0) >= 1
        or detail.get("latin_bigram")
    )


def _decision_min_score(detail: dict) -> float:
    """分值门槛：有名称级长片段时用 1.5，否则收紧到 2.0"""
    if detail.get("name_contain") or detail.get("lcs", 0) >= 3 or detail.get("name_trigrams", 0) >= 1:
        return MIN_DECISION_MATCH_SCORE
    return MIN_DECISION_MATCH_SCORE_STRICT


def _get_hs4(code: str) -> str:
    return code.replace(".", "")[:4]


def _enrich_name(item: dict) -> str:
    name = item.get("name", "")
    hs4 = _get_hs4(item["hs_code"])
    desc = HS4_DESCRIPTIONS.get(hs4, "")
    if desc and desc not in name:
        return f"{desc}；{name}" if name else desc
    return name


# 同义词词典
SYNONYMS: dict[str, list[str]] = {
    "口红": ['唇用化妆品', '唇', '化妆品', '3304.1000'],
    "唇膏": ['唇用化妆品', '唇', '化妆品', '3304.1000'],
    "唇彩": ['唇用化妆品', '唇', '化妆品'],
    "眼影": ['眼用化妆品', '化妆品'],
    "睫毛膏": ['眼用化妆品', '化妆品'],
    "粉底": ['化妆品', '粉'],
    "防晒霜": ['化妆品', '护肤'],
    "面膜": ['化妆品', '护肤'],
    "t恤": ['针织衬衫', '棉制', 'T恤衫', '汗衫', '背心', '6109'],
    "t血": ['针织衬衫', '棉制', 'T恤衫', '6109'],
    "短袖": ['针织衬衫', '棉制', 'T恤衫', '汗衫', '6109'],
    "衬衫": ['针织衬衫', '棉制', 'T恤衫', '6105', '6205'],
    "汗衫": ['棉制', 'T恤衫', '背心', '6109'],
    "背心": ['棉制', 'T恤衫', '背心', '6109'],
    "裤子": ['裤子', '长裤', '牛仔裤'],
    "牛仔裤": ['裤子', '牛仔裤'],
    "裙子": ['连衣裙', '裙子'],
    "连衣裙": ['连衣裙'],
    "外套": ['夹克', '上衣', '外套'],
    "羽绒服": ['羽绒服', '夹克'],
    "鞋子": ['鞋靴', '鞋'],
    "运动鞋": ['鞋靴', '运动鞋'],
    "高跟鞋": ['鞋靴'],
    "包包": ['包', '手提包', '背包'],
    "手提包": ['包', '手提包'],
    "背包": ['包', '背包'],
    "钱包": ['钱包', '包'],
    "手机": ['电话机', '移动电话', '智能手机', '8517.1300'],
    "智能手机": ['电话机', '移动电话', '智能手机', '8517.1300'],
    "手机壳": ['手机保护壳', '3926'],
    "充电器": ['充电器', '电源', '8504'],
    "数据线": ['电缆', '电线', '8544'],
    "蓝牙耳机": ['耳机', '耳塞', '8518.3000'],
    "耳机": ['耳机', '耳塞', '8518.3000'],
    "电脑": ['自动数据处理设备', '便携式', '微型机', '8471'],
    "笔记本电脑": ['便携式自动数据处理设备', '其他', '自动数据处理设备', '8471.3090'],
    "手提电脑": ['便携式自动数据处理设备', '其他', '8471.3090'],
    "平板": ['平板电脑', '便携式', '自动数据处理设备', '8471.3010'],
    "平板电脑": ['平板电脑', '便携式', '自动数据处理设备', '8471.3010'],
    "键盘": ['键盘', '输入设备'],
    "鼠标": ['鼠标', '输入设备'],
    "手表": ['手表', '钟表', '9102'],
    "智能手表": ['手表', '钟表', '9102'],
    "玩具": ['玩具'],
    "乐高": ['玩具', '积木'],
    "书": ['书', '印刷品'],
    "书籍": ['书', '印刷品'],
    "奶粉": ['奶粉', '乳粉', '0402'],
    "咖啡": ['咖啡', '0901.2100', '0901', '焙炒咖啡'],
    "咖啡豆": ['咖啡', '0901.2100', '0901'],
    "生咖啡豆": ['未焙炒咖啡', '0901.1100', '0901'],
    "速溶咖啡": ['咖啡精汁', '2101.1100', '2101'],
    "茶叶": ['茶', '0902'],
    "红酒": ['葡萄酒', '2204'],
    "葡萄酒": ['葡萄酒', '2204'],
    "啤酒": ['麦芽酿造的啤酒', '2203'],
    "白酒": ['蒸馏酒', '2208'],
    "椅子": ['坐具', '椅子', '9401'],
    "办公椅": ['坐具', '椅子', '9401'],
    "桌子": ['桌子', '办公', '9403'],
    "书桌": ['桌子', '办公', '9403'],
    "家具": ['家具', '9403'],
    "灯": ['灯具', '照明', '9405'],
    "台灯": ['灯具', '照明', '9405'],
    "电池": ['电池', '8507'],
    "充电宝": ['锂离子电池', '8507.6000', '蓄电池', '移动电源'],
    "移动电源": ['锂离子电池', '8507.6000', '蓄电池'],
    "雨伞": ['雨伞', '伞', '6601'],
    "眼镜": ['眼镜', '9004'],
    "太阳镜": ['眼镜', '太阳镜', '9004'],
    "戒指": ['首饰', '戒指', '7117'],
    "项链": ['首饰', '项链', '7117'],
    "化妆品": ['化妆品', '3304'],
    "护肤品": ['化妆品', '护肤', '3304'],
    "水杯": ['杯', '餐具', '3924', '6912', '7323'],
    "杯子": ['杯', '餐具', '3924', '6912', '7323'],
    "保温杯": ['杯', '7323', '3924'],
    "锅": ['厨房器具', '炊具', '7323'],
    "不锈钢锅": ['厨房器具', '炊具', '7323.9300'],
    "不粘锅": ['厨房器具', '炊具', '7323'],
    "零食": ['食品', '零食'],
    "巧克力": ['巧克力', '食品', '1806'],
    "饼干": ['饼干', '食品'],
    "坚果": ['坚果', '食品'],
    "乌龙茶": ['半发酵茶', '茶叶', '0902'],
    "罗非鱼": ['熏鱼', '鱼', '0305'],
    "乳清粉": ['乳清', '0404'],
    "鹅肝": ['肥肝', '鹅肝'],
    "鲸鱼油": ['鲸油', '海生哺乳动物', '1504'],
    "馄饨": ['包馅面食', '饺子', '1902'],
    "蜂胶": ['蜂胶', '保健食品', '2106'],
    "菊花": ['菊花', '药料用植物', '1211'],
    "牛油果": ['鳄梨', '0804'],
    "鸡肝": ['动物肝', '1602'],
    "冰淇淋": ['冰制食品', '雪糕', '2105'],
    "棒棒糖": ['糖果', '硬糖', '1704'],
    "蛋糕": ['糕点', '烘焙糕饼', '1905'],
    "松子": ['松仁', '坚果', '0802'],
    "果汁": ['水果汁', '2009'],
    "扁豆": ['豇豆', '菜豆', '0708'],
    "汾酒": ['白酒', '蒸馏酒', '2208'],
    "粽子": ['糯米制品', '谷物制品', '1904'],
    "活鸡": ['家禽', '鸡', '0105'],
    "种鸡": ['改良种用', '0105.9410'],
    "绿茶": ['茶叶', '0902'],
    "螃蟹": ['蟹', '0306'],
    "大闸蟹": ['0306.3391'],
    "刺身": ['鱼片', '0304'],
    "小麦粉": ['面粉', '1101'],
    "花生油": ['1508'],
    "番茄酱": ['番茄沙司', '2103'],
    "方便面": ['即食面', '1902'],
    "薯片": ['马铃薯片', '2005'],
    "牛肉干": ['牛肉制品', '1602'],
    "西装": ['西服', '套装', '6203'],
    "羊毛衫": ['针织套头衫', '6110'],
    "皮鞋": ['皮革面鞋', '6403'],
    "皮衣": ['皮革衣服', '4203'],
    "塑料杯": ['塑料餐具', '3924'],
    "玻璃杯": ['玻璃器皿', '7013'],
    "陶瓷碗": ['陶瓷餐具', '6912'],
    "纸箱": ['纸板箱', '4819'],
    "羽毛球拍": ['球拍', '9506'],
    "自行车": ['脚踏车', '8712'],
    "空调": ['空气调节器', '8415'],
    "冰箱": ['冷藏冷冻箱', '8418'],
    "枕头": ['寝具', '9404'],
    "黄酒": ['发酵饮料', '2206'],
    "食盐": ['食用盐', '2501'],
}



def _expand_keyword(kw: str) -> list:
    """扩展关键词：原词 + 同义词，去重保序（长key优先匹配）"""
    expanded = [kw]
    sorted_keys = sorted(SYNONYMS.keys(), key=len, reverse=True)
    matched_keys = set()
    for key in sorted_keys:
        if any(key in mk or mk in key for mk in matched_keys):
            continue
        if len(kw) <= 2:
            matched = (key == kw)
        else:
            matched = (key in kw or kw in key)
        if matched:
            matched_keys.add(key)
            for s in SYNONYMS[key]:
                if s not in expanded:
                    expanded.append(s)
    return expanded


def _is_cjk(ch: str) -> bool:
    """判断字符是否为中日韩统一表意文字（过滤数字/单位/符号组成的伪bigram）"""
    return '\u4e00' <= ch <= '\u9fff'


# ─── search_hs（HS 编码文本检索）的相关性下限（2026-10-15 补，体检 G3）──────
# 背景：决策库那条路径（search_classification_decisions）2026-10-14 已加下限，
# 但 search_hs 没有，实测：
#   · 预置表直匹配路径 `if key.lower() in kw` 只要键是查询的**子串**就直接给 500 分
#     →「量子芯片」命中预置键「芯片」= 8542.3190(500)、「元宇宙眼镜」命中「眼镜」= 9004.9090(500)；
#   · 模糊评分路径 `if best_score >= 10.0` 允许"纯 2 字片段"（bigram）凑分
#     →「月球土壤」= 8432.3111(45)、「暗物质储存瓶」= 0401.1000(45) 等噪音。
# 口径与决策库侧一致（结构门槛 + 分值门槛），**允许返回空**（空 = 本地税则文本无对应品名）。
MIN_HS_MATCH_SCORE = 30.0         # 有名称级证据时的分值门槛
MIN_HS_MATCH_SCORE_STRICT = 60.0  # 只有弱证据（非名称级）时的收紧门槛
MIN_HS_RAW_SCORE = 10.0           # 旧的"低分过滤"原始门槛（保留，作为最底层过滤）
MIN_PRESET_KEY_PIECE = 3          # 预置键 != 整个查询时，键与查询的最长公共片段下限


def _hs_name_detail(search_kw: str, name_norm: str) -> dict:
    """名称级证据度量：把命中的检索词与该编码的**品名文本**比对。

    "品名文本" = 该 8 位编码自身的 name + 其 4 位品目条文（HS4_DESCRIPTIONS）。
    为什么必须含品目条文：本库的 8 位 name 字段有不少是"解释性片段"而非品名
    （实例：2614.0000 的 name 是"钛矿砂及其精矿"，而 8432.3111 的 name 是一整句
    "，是指在未经耕整、有作物残茬覆盖的土地上，不实行任何土壤耕作"），
    品目条文才是法定的商品描述。**不含** description/category 这两个更宽的长文本字段
    （那是"月球土壤"这类查询能凑出 45 分噪音的来源）。
    与 _decision_relevance 同源：复用 _content_ngrams / _longest_common_piece / _LATIN_OR_DIGIT。
    """
    sk = _normalize(search_kw)
    return {
        "kw_in_name": bool(sk) and sk in name_norm,
        "name_in_kw": bool(name_norm) and len(name_norm) >= 4 and name_norm in sk,
        "lcs": _longest_common_piece(sk, name_norm),
        "name_trigrams": sum(1 for k in _content_ngrams(sk, 3) if k in name_norm),
        "latin_bigram": any(k in name_norm and _LATIN_OR_DIGIT.search(k)
                            for k in _content_ngrams(sk, 2)),
    }


def _is_name_level_hs_match(detail: dict) -> bool:
    """结构门槛：必须有名称级证据。

    纯汉字的单个 2 字片段（"芯片""土壤""储存"）**不算**证据；含拉丁/数字的 2 字片段
    （"T恤""4G"）稀有度高，可以单独作为证据。
    """
    return bool(
        detail.get("kw_in_name")
        or detail.get("name_in_kw")
        or detail.get("lcs", 0) >= 3
        or detail.get("name_trigrams", 0) >= 1
        or detail.get("latin_bigram")
    )


_PRESET_LEXICON: list = []


def _preset_lexicon() -> list:
    """本工具认识的词表（预置键 + 同义词 + 税则品名 + 品目条文），首次调用时构建并缓存。"""
    global _PRESET_LEXICON
    if not _PRESET_LEXICON:
        texts = [str(k) for k in PRECISE_PRESET]
        for k, vs in SYNONYMS.items():
            texts.append(str(k))
            texts.extend(str(v) for v in vs)
        texts.extend(str(it.get("name", "")) for it in HS_CODES)
        texts.extend(str(v) for v in HS4_DESCRIPTIONS.values())
        _PRESET_LEXICON = [t for t in (_normalize(x) for x in texts) if t]
    return _PRESET_LEXICON


def _modifier_attested(residual: str) -> bool:
    """去掉预置键之后剩下的修饰词，是否被本工具词典认识。

    长度 < 2 的修饰词一律认可（"铜纽扣"的"铜"、"铁钉"的"铁"这类单字材质前缀）。
    词典里查不到的修饰词（"量子""元宇宙""月球""暗物质""反重力"）说明这个说法
    **超出本工具的词表**，不进入确定性直返，交由模糊评分 + 相关性下限判定。
    """
    r = _normalize(residual)
    if len(r) < 2:
        return True
    return any(r in t for t in _preset_lexicon())


def _preset_match_ok(key: str, kw: str) -> bool:
    """预置表的结构门槛：确定性品名表只在"整个查询就是该品名（或其实例）"时才直返。

    允许：键 == 整个查询；键与查询共享 >=3 字连续片段（"保温杯" ∈ "不锈钢保温杯"）；
          键本身含拉丁/数字（"t恤" ∈ "棉制T恤"、"4G"）；
          剩余修饰词被本工具词典认识（"医用"+"口罩"、"铜"+"纽扣"、"铁矿"+"钛"）。
    拒绝：修饰词在词表里查不到（"量子"+"芯片"、"元宇宙"+"眼镜"）——
          此时落入模糊评分，再由相关性下限决定是否返回（实测这类查询返回空或低分）。
    """
    if key.lower() == kw:
        return True
    if _LATIN_OR_DIGIT.search(key):
        return True
    if _longest_common_piece(_normalize(key), _normalize(kw)) >= MIN_PRESET_KEY_PIECE:
        return True
    return _modifier_attested(kw.replace(key.lower(), "", 1))


def search_hs(query: str, top_k: int = 5) -> list[dict]:
    """搜索HS编码，返回Top K结果（移植税则通修复版：预置直匹配→同义词扩展→多层评分→HS前缀过滤）

    相关性下限（2026-10-15 补）：
    - 预置直匹配路径加结构门槛 _preset_match_ok：键必须是整个查询、或与查询共享 >=3 字片段、
      或含拉丁/数字、或"键 + 词典内修饰词"；修饰词不在词表里（"量子芯片""元宇宙眼镜"）
      则不直返，落入模糊评分；
    - 模糊评分路径加"结构门槛 + 分值门槛"：命中词必须在**品名文本**（8 位品名 + 4 位品目条文）
      上有名称级证据（_is_name_level_hs_match），名称级证据下限 MIN_HS_MATCH_SCORE=30，
      只有弱证据时收紧到 MIN_HS_MATCH_SCORE_STRICT=60。
    **允许返回空**（空 = 本地税则里没有对应品名，由上层按"无匹配"处理，不得编造）。
    """
    kw = query.lower().strip()
    if not kw:
        return []

    # 配件防护：查询词为配件（含"膜/壳/套/贴/支架"等）时，跳过主机类预置键，
    # 避免"手机钢化膜"被"手机"预置命中归到 8517.1300
    accessory_markers = ("膜", "壳", "套", "贴", "支架", "挂绳", "充电器", "数据线", "底座", "保护")
    host_markers = ("手机", "电脑", "平板", "电视", "相机", "空调", "冰箱", "移动电话", "电话机", "智能手机")
    is_accessory = any(m in kw for m in accessory_markers)

    # 0) 精确预置表直匹配（最高优先级，长key优先，兼容dict/str值）
    # 配件防护只跳过"主机键"（键本身是手机/平板等），不跳过"手机钢化膜"这类精确配件键
    # 结构门槛：键必须是整个查询/共享>=3字片段/含拉丁数字，否则不直返（见 _preset_match_ok）
    for key in sorted(PRECISE_PRESET.keys(), key=len, reverse=True):
        if is_accessory and any(key == h for h in host_markers):
            continue
        if key.lower() in kw and _preset_match_ok(key, kw):
            _v = PRECISE_PRESET[key]
            code = _v["hs_code"] if isinstance(_v, dict) else _v
            item = HS_CODE_INDEX.get(code)
            if item:
                return [{
                    "hs_code": item["hs_code"],
                    "name": _enrich_name(item),
                    "category": item.get("category", ""),
                    "score": 500.0,
                    "match_type": "precise_preset",
                }]

    # 1) 同义词扩展；配件查询剔除主机类同义词（手机→8517.1300 等），避免编码前缀霸榜
    keywords = _expand_keyword(kw)
    if is_accessory:
        keywords = [k for k in keywords if not any(h in k for h in host_markers)]

    scored = []
    for item in HS_CODES:
        name = _normalize(item.get("name", ""))
        desc = _normalize(item.get("description", ""))
        cat = _normalize(item.get("category", ""))
        hs4 = _get_hs4(item.get("hs_code", ""))
        hs4_desc = _normalize(HS4_DESCRIPTIONS.get(hs4, ""))
        hs_code = item.get("hs_code", "")
        text = f"{name} {desc} {cat} {hs4_desc} {hs_code}".lower()
        if not text.strip():
            continue

        best_score = 0.0
        best_kw = ""
        best_is_code = False
        for search_kw in keywords:
            # HS编码前缀匹配（8位精确给400分，4位品目给60分）
            # 4位前缀分必须低于同义词精确分（85），否则"0207"这类同义词编码会让鸡类条目霸榜
            if search_kw.replace(".", "").isdigit() and hs_code.startswith(search_kw):
                score = 400.0 if len(search_kw.replace(".", "")) >= 8 else 60.0
                if score > best_score:
                    best_score = score
                    best_kw = search_kw
                    best_is_code = True
                continue

            # 提取连续2字词：仅保留纯汉字bigram。
            # 过滤数字/单位/符号bigram（如"2.5kg活鸡种用"→"2."".5""5k""kg""g活"），
            # 避免命中无关编码（如"05"命中3105/4105/7105→3105.9010化肥霸榜）
            bigrams = [search_kw[i:i + 2] for i in range(len(search_kw) - 1)
                       if " " not in search_kw[i:i + 2]
                       and _is_cjk(search_kw[i]) and _is_cjk(search_kw[i + 1])]

            # 1. 精确子串匹配（最高分）
            if search_kw in text:
                base = 100.0 if search_kw == kw else 85.0
                # 同义词命中机械类条目降权：如"坚果"精确命中"水果、坚果或蔬菜加工机器"，
                # 原查询词不含机械语义时按泛词污染降权（应归0802松子而非8438加工机器）
                if search_kw != kw and any(m in text for m in ("机器", "设备", "装置", "机械")) \
                        and not any(m in kw for m in ("机器", "机", "器", "设备", "装置", "机械")):
                    base *= 0.4
                score = base - text.index(search_kw) * 0.05
            else:
                # 2. 连续2字词匹配
                matched_bigrams = [b for b in bigrams if b in text]
                if matched_bigrams:
                    base = 30.0 if search_kw == kw else 22.0
                    score = base + len(matched_bigrams) * 15.0
                    for i in range(len(search_kw) - 2):
                        trigram = search_kw[i:i + 3]
                        if " " not in trigram and all(_is_cjk(c) for c in trigram) and trigram in text:
                            score += 10.0
                else:
                    # 3. 单字匹配（兜底，大幅降权，要求匹配率高；仅汉字参与）
                    chars = [c for c in search_kw if _is_cjk(c)]
                    if not chars:
                        continue
                    unique_chars = set(chars)
                    matched = sum(1 for c in unique_chars if c in text)
                    ratio = matched / len(unique_chars)
                    if ratio < 0.7:
                        continue
                    base = 8.0 if search_kw == kw else 3.0
                    score = ratio * base

            if score > best_score:
                best_score = score
                best_kw = search_kw
                best_is_code = False

        # 低分过滤（最底层）：仅单字弱匹配（<=8分）视为噪音
        if best_score < MIN_HS_RAW_SCORE:
            continue

        # 相关性下限（结构门槛 + 分值门槛）：编码前缀命中是确定性查码，直接放行；
        # 其余必须先有名称级证据（品名 + 品目条文），否则分值门槛收紧到 60。
        if not best_is_code:
            detail = _hs_name_detail(best_kw, _normalize("%s %s" % (name, hs4_desc)))
            floor = (MIN_HS_MATCH_SCORE if _is_name_level_hs_match(detail)
                     else MIN_HS_MATCH_SCORE_STRICT)
            if best_score < floor:
                continue

        scored.append((best_score, item))

    scored.sort(key=lambda x: x[0], reverse=True)

    # HS编码层级过滤：同义词中含具体HS前缀时，优先返回同子目结果
    hs_prefixes = []
    for k in keywords:
        k_clean = k.replace(".", "")
        if k_clean.isdigit() and len(k_clean) >= 4:
            hs_prefixes.append(k_clean[:6])
    hs_prefixes = list(set(hs_prefixes))
    if hs_prefixes and scored:
        prefix_matches = [(s, item) for s, item in scored
                          if any(item.get("hs_code", "").replace(".", "")[:6] == p for p in hs_prefixes)]
        if len(prefix_matches) >= 2:
            scored = prefix_matches
        else:
            non_prefix = [(s * 0.5, item) for s, item in scored
                          if not any(item.get("hs_code", "").replace(".", "")[:6] == p for p in hs_prefixes)]
            scored = prefix_matches + non_prefix
            scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, item in scored[:top_k]:
        results.append({
            "hs_code": item["hs_code"],
            "name": _enrich_name(item),
            "category": item.get("category", ""),
            "score": round(score, 2),
            "match_type": "fuzzy",
        })
    return results

def get_hs_detail(hs_code: str) -> dict | None:
    """获取HS编码详情"""
    item = HS_CODE_INDEX.get(hs_code)
    if not item:
        return None
    # 查出口退税率（8位编码，去掉点）
    code8 = hs_code.replace(".", "")[:8]
    export_rate = EXPORT_TAX_RATES.get(code8, {})
    # 查申报要素
    decl = DECLARATION_ELEMENTS.get(hs_code, {})
    return {
        "hs_code": item["hs_code"],
        "name": _enrich_name(item),
        "category": item.get("category", ""),
        "unit": item.get("unit", export_rate.get("unit", "")),
        "export_tax_rate": export_rate.get("tsl", "暂缺"),
        "export_tax_rate_source": "出口退税率文库2026B版",
        "import_tax_rate": item.get("import_tariff", item.get("import_tax_rate", "未知")),
        "provisional_tax_rate": item.get("provisional_tariff", None),
        "vat_rate": item.get("vat_rate", "未知"),
        "consumption_tax": item.get("consumption_tax", "未知"),
        "supervision": item.get("supervision", ""),
        "declaration_elements": {
            "classify": decl.get("classify_elements", ""),
            "price": decl.get("price_elements", ""),
            "other": decl.get("other_elements", ""),
        },
    }


def _extract_keywords(text: str) -> list[str]:
    """【已弃用，2026-10-14 起无调用者】从中文文本中提取关键词（2字词和3字词）。

    保留原因：外部脚本/历史用例可能引用。当前检索评分改用 _content_ngrams +
    _longest_common_piece（见 search_classification_decisions）。
    旧实现的问题：先用停用字过滤再重组 2 字词，会产出"能手"（来自"智能手"）这类
    跨词伪 bigram，把"智能手机"错误匹配到"钢铁制无线自拍杆"。
    """
    text_norm = _normalize(text)
    # 去掉常见停用字
    stop = set("的用了和与及或在是有我你他她它这那一个上下里外中")
    filtered = "".join(c for c in text_norm if c not in stop)
    keywords = set()
    # 2字词
    for i in range(len(filtered) - 1):
        kw = filtered[i:i+2]
        if len(kw) == 2:
            keywords.add(kw)
    # 3字词（从原文提取，保留更多信息）
    for i in range(len(text_norm) - 2):
        kw = text_norm[i:i+3]
        if len(kw) == 3 and not any(c in stop for c in kw):
            keywords.add(kw)
    return list(keywords)


def search_classification_decisions(query: str) -> list[dict]:
    """搜索商品归类决定（536条归类决定 + 1420条预裁定），按相关度排序。

    相关性下限（2026-10-14 整改）：
    - 旧实现 `if score > 0` 几乎对任何输入都返回 5 条，实测"量子芯片"命中"组织芯片"。
    - 现同时施加两个门槛：结构门槛 _is_relevant_decision_match + 分值门槛
      _decision_min_score（1.5 / 无名称级片段时收紧到 2.0）。
      **允许返回空列表**（空 = 无相关先例，由上层按"无先例处理"规则回答，
      而不是拿弱相关决定充数）。
    """
    query_norm = _normalize(query)
    results = []
    seen_ids = set()

    for d in CLASSIFICATION_DECISIONS:
        if not isinstance(d, dict):
            continue
        decision_id = d.get("decision_id", "")
        code = d.get("hs_code", "")
        name = d.get("product_name", "")
        desc = d.get("description", "")
        basis = d.get("decision_basis", "")
        year = d.get("year", 0)
        name_norm = _normalize(name)
        text_norm = _normalize(f"{decision_id} {code} {name} {desc} {basis}")

        score, detail = _decision_relevance(query_norm, name_norm, text_norm)
        # 依据冲突组降权（不改数据本身，只调排序与标注）
        conflict = bool(d.get("conflict_group"))
        if conflict:
            score = round(score * _CONFLICT_PENALTY, 2)
            detail["conflict"] = True
        if score < _decision_min_score(detail) or not _is_relevant_decision_match(detail):
            continue
        if decision_id in seen_ids:
            continue
        seen_ids.add(decision_id)

        # 年份只用于同分时的排序偏好（权重很小，不得把弱相关项抬进结果）
        year_score = year if isinstance(year, int) else 0
        item = {
            "decision_id": decision_id,
            "hs_code": code,
            "name": name,
            "description": desc[:200],
            "basis": basis[:200],
            "year": year,
            "announcement": d.get("announcement", ""),
            "_score": score + year_score * 0.001,
            "_match_type": ("name_contain" if detail["name_contain"]
                            else ("text_contain" if detail["text_contain"]
                                  else "name_ngram")),
        }
        if conflict:
            # 明确告知上层：该记录所在组存在依据冲突，不得单独采信
            item["conflict_note"] = d.get("conflict_note", "")
            item["conflict_group_ids"] = (d.get("conflict_group") or {}).get("decision_ids", [])
            item["_conflict_penalty"] = _CONFLICT_PENALTY
        results.append(item)

    # 按相关度+年份倒序排列
    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        del r["_score"]
        del r["_match_type"]

    # 向量检索补充：仅当关键词检索为空时兜底。
    # 注意：向量索引的嵌入文本对 1420 条预裁定只承载"商品名称"信息（description 为模板串），
    # 故此处必须用 MIN_DECISION_VECTOR_SIM 做下限，避免兜底变成本地版幻觉。
    if len(results) == 0:
        try:
            from agent.tools.vector_search import vector_search_decisions, MIN_DECISION_VECTOR_SIM
            vec_results = vector_search_decisions(query, top_k=5)
            for vr in vec_results:
                if vr.get("vector_score", 0.0) < MIN_DECISION_VECTOR_SIM:
                    continue
                results.append({
                    "decision_id": vr["decision_id"],
                    "hs_code": vr["hs_code"],
                    "name": vr["product_name"],
                    "description": vr["description"][:200],
                    "basis": vr["decision_basis"][:200],
                    "year": vr["year"],
                    "announcement": "",
                    "_source": "vector",
                    "_vector_score": vr["vector_score"],
                })
        except Exception:
            # 向量检索失败/无 key 时保持空结果（不编造先例）
            pass

    return results[:5]


if __name__ == "__main__":
    # 自测
    for q in ["口红", "笔记本电脑", "纯棉T恤", "咖啡", "不锈钢锅"]:
        results = search_hs(q, top_k=3)
        print(f"\n=== {q} ===")
        for r in results:
            print(f"  {r['hs_code']} ({r['score']:.1f}) {r['name'][:50]}")
