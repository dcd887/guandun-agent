"""
LLM调用缓存 — 严格精确匹配（生产路径唯一启用）+ 语义匹配（兼容层）

【2026-10-16 修复：命中率为 0 / 写了读不到】
实测根因（原始证据见 DSH输出/项目体检/关盾语义缓存修复.md）：
  1) _TTL=3600s 太短，且 _save() 会把过期条目真正删除 —— 上一次会话写下的条目，
     只要超过 1 小时就永远读不到（实测磁盘 18/18 条、历史备份 128/128 条全部过期）。
  2) orchestrator 用 is_single_turn=(history is None) 同时门控缓存的读与写，而 Gradio
     前端从第 2 条消息起必然带 history -> 生产路径实际永不读、永不写（实测 UI 形状 3 轮
     全部 miss，且每轮都真实调用了模型）。
  3) 只追命中率不追正确性：相似度/子串命中会把 A 商品的答案当 B 商品的答案返回
     （实测 "聚乙烯"→"聚乙烯醇"、"保温杯"→"保温瓶" 被判为命中，答案文本完全相同）。

现行口径（保守）：
  · 键 = sha256(canonical JSON{ schema, generation, normalize(query), context_sha, model })
    确定性、不含时间戳/随机数/会话 id；"问题 / 上下文 / 模型"任一不同即不命中。
  · 生产入口只用 get_exact()（严格精确），绝不返回相似问题的答案。
  · 真正的失效靠 generation 指纹：知识库文件或 agent 代码任一变更，全部条目立即失效；
    _TTL 退化为安全网（默认 7 天，CACHE_TTL_SECONDS 可覆盖）。
  · 计数落盘 llm_cache_stats.json，跨进程可测真实命中率。
  · CACHE_DISABLE=1 可整体关闭缓存。

【语义匹配兼容层】get() 仍保留旧的 bigram-Jaccard 行为，只为既有测试与历史调用；
  生产入口 agent.orchestrator.chat()/chat_workflow() 一律走 get_exact()。
  语义命中一旦发生会打印一行告警，便于发现误用（CACHE_SEMANTIC=0 可关闭）。

【隐私口径 — 2026-10-14】写入缓存的条目不保存原始问句：只保存
  _norm（规范化问句，语义匹配必需）、_query_sha（原文 SHA256 前 16 位）、_query_len；
  上下文只保存 16 位摘要 _ctx（不可反推）。CACHE_RAW_QUERY=1 时才保留原文（本地排查）。
过期/换代条目在 _save() 时会被真正删除（旧实现只跳过不清理，缓存文件无限增长）。
"""
import json
import hashlib
import time
import os
import re
import atexit
from pathlib import Path

_CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
_CACHE_FILE = _CACHE_DIR / "llm_cache.json"
_STATS_FILE = _CACHE_DIR / "llm_cache_stats.json"

# 键构造版本：任何影响"同一问题是否应命中"的改动都必须改这里（否则旧条目会被误命中）
_KEY_SCHEMA = "v2-canonical"

# 安全网 TTL（默认 7 天）。真正的失效是 generation 指纹：知识库/代码一变即全部失效。
_TTL = int(os.environ.get("CACHE_TTL_SECONDS", str(7 * 86400)))
_MAX_ENTRIES = int(os.environ.get("CACHE_MAX_ENTRIES", "2000"))
_SEMANTIC_THRESHOLD = 0.45  # 语义相似度阈值（短文本bigram Jaccard）— 仅兼容层使用
_SEMANTIC_ENABLED = os.environ.get("CACHE_SEMANTIC", "1") != "0"  # 兼容层开关（生产不经过它）

# generation 指纹纳入范围：知识库数据 + agent 全部源码（含本文件）
_KNOWLEDGE_FILES = (
    "data/classification_decisions.json",
    "data/knowledge_base_merged.json",
    "data/chapter_notes.json",
    "data/boundary_rules.json",
    "data/rules.json",
    "data/classification_rules.json",
    "data/clarification_rules.json",
    "data/hs_codes_full.json",
    "data/preset_codes.json",
    "data/invalid_decisions.json",
    "data/regulations.json",
    "data/origin_rules/agreements.json",
    "data/origin_rules/non_preferential.json",
)
_GEN_MEMO = {"value": None, "at": 0.0}
_GEN_MEMO_TTL = 30.0  # 秒；避免每次读写都去 stat 一堆文件
_SEM_WARNED = {"done": False}

# 加工状态关键词 — 包含这些词的查询禁用语义缓存，避免"卤鸡胗"命中"冻鸡胗"
_PROCESSING_KEYWORDS = [
    "卤", "熟", "罐头", "预烧制", "未烧制", "烧制",
    "冷冻", "冻", "新鲜", "鲜", "生", "干", "熏",
    "盐腌", "盐渍", "烤", "炸", "煮", "蒸", "腌制",
    "真空包装", "即食", "速食", "脱水", "烘干", "冻干",
]

# 同义词替换表（归类查询常见表达）
_SYNONYMS = {
    "hs编码": "", "hs code": "", "hs": "",
    "归哪": "", "归类": "", "归什么": "", "归什么编码": "",
    "编码": "", "税号": "", "税则号": "",
    "查询": "", "查一下": "", "查": "",
    "请问": "", "帮我": "", "我想知道": "",
    "的": "", "是": "", "呢": "", "吗": "", "啊": "", "吧": "",
    "进口": "", "出口": "",
    "商品": "", "产品": "", "物品": "",
}

_cache: dict[str, dict] = {}
_loaded = False
_stats = {"exact_hit": 0, "semantic_hit": 0, "strict_hit": 0, "miss": 0}


# ────────────────────────── 基础工具 ──────────────────────────

def _canonical(obj) -> str:
    """规范化 JSON：键排序、无多余空白 —— 同一语义内容永远得到同一字符串"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _generation() -> str:
    """知识库 + agent 源码的内容指纹（size+mtime）。任一变更 → 全部缓存条目失效。"""
    now = time.time()
    if _GEN_MEMO["value"] is not None and now - _GEN_MEMO["at"] < _GEN_MEMO_TTL:
        return _GEN_MEMO["value"]
    root = Path(__file__).resolve().parent.parent
    items = []
    for rel in _KNOWLEDGE_FILES:
        try:
            st = (root / rel).stat()
            items.append([rel, st.st_size, st.st_mtime_ns])
        except OSError:
            items.append([rel, -1, -1])
    try:
        for p in sorted((Path(__file__).resolve().parent).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            st = p.stat()
            items.append([str(p.relative_to(root)).replace("\\", "/"), st.st_size, st.st_mtime_ns])
    except OSError:
        pass
    items.sort(key=lambda x: x[0])
    value = _sha256(_canonical({"schema": _KEY_SCHEMA, "files": items}))[:32]
    _GEN_MEMO["value"] = value
    _GEN_MEMO["at"] = now
    return value


def context_digest(history) -> str:
    """上下文摘要：只对 role/content(/tool_call_id) 取哈希，不落原文，会话 id 不参与。"""
    if not history:
        return ""
    items = []
    for m in history:
        if isinstance(m, dict):
            items.append([str(m.get("role", "")), str(m.get("content", "")),
                          str(m.get("tool_call_id", ""))])
        else:
            items.append([str(getattr(m, "role", "")), str(getattr(m, "content", "")),
                          str(getattr(m, "tool_call_id", ""))])
    return _sha256(_canonical(items))[:16]


def _make_key(query: str, context: str = "", model: str = "") -> str:
    """确定性缓存键：规范化问句 + 上下文摘要 + 模型 + 换代指纹（无时间戳/随机/会话 id）"""
    payload = {
        "s": _KEY_SCHEMA,
        "g": _generation(),
        "q": _normalize(query or ""),
        "c": context or "",
        "m": model or "",
    }
    return _sha256(_canonical(payload))


def _is_stale(entry: dict) -> bool:
    """过期（超过 _TTL）或换代（generation 变了）→ 不可用"""
    if time.time() - entry.get("_ts", 0) > _TTL:
        return True
    return entry.get("_gen") != _generation()


def _public(entry: dict) -> dict:
    """对外返回：剥掉 _ 前缀的内部字段"""
    return {k: v for k, v in entry.items() if not k.startswith("_")}


# ────────────────────────── 落盘 ──────────────────────────

def _load():
    global _cache, _loaded
    if _loaded:
        return
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if _CACHE_FILE.exists():
        try:
            with open(_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            _cache = data if isinstance(data, dict) else {}
        except Exception:
            _cache = {}
    _load_stats()
    _loaded = True


def _purge():
    """清理过期/换代条目（旧实现只跳过不删除，文件会无限增长）"""
    global _cache
    _cache = {k: v for k, v in _cache.items() if not _is_stale(v)}


def _save():
    """原子写盘 + 清理 + 计数落盘"""
    global _cache
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _purge()
    if len(_cache) > _MAX_ENTRIES:
        newest = sorted(_cache.items(), key=lambda kv: kv[1].get("_ts", 0), reverse=True)
        _cache = dict(newest[:_MAX_ENTRIES])
    tmp = Path(str(_CACHE_FILE) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False)
    os.replace(tmp, _CACHE_FILE)
    _save_stats()


def _save_stats():
    """命中/未命中计数落盘 —— 跨进程可测（进程内计数每次启动都会归零）"""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = dict(_stats)
        payload["_updated_at"] = time.time()
        payload["_model_calls_saved"] = _stats["exact_hit"] + _stats["semantic_hit"]
        with open(_STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        _STATS_FLUSH["at"] = time.time()
    except Exception:
        pass


_STATS_FLUSH = {"at": 0.0, "interval": 2.0}


def _save_stats_throttled():
    """读路径上也要落盘（否则只读会话的命中数永远留不下来），但最多 2 秒一次。"""
    if time.time() - _STATS_FLUSH["at"] >= _STATS_FLUSH["interval"]:
        _save_stats()


def _load_stats():
    if not _STATS_FILE.exists():
        return
    try:
        with open(_STATS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in _stats:
                _stats[k] = max(_stats[k], int(data.get(k, 0) or 0))
    except Exception:
        pass


def flush_stats():
    """显式把当前计数落盘（只读会话也能留下命中率证据）"""
    _save_stats()


# 进程正常退出时兜底落盘一次，避免"最后 2 秒的命中"丢失
atexit.register(_save_stats)


# ────────────────────────── 规范化 / 相似度（兼容层） ──────────────────────────

def _normalize(query: str) -> str:
    """规范化查询：小写、去标点、同义词替换、去空格"""
    q = (query or "").lower().strip()
    # 同义词替换
    for syn, repl in _SYNONYMS.items():
        q = q.replace(syn, repl)
    # 去标点和特殊字符
    q = re.sub(r'[^\w\u4e00-\u9fff]', '', q)
    return q


def _bigrams(text: str) -> set[str]:
    """字符级bigram集合"""
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i+2] for i in range(len(text)-1)}


def _jaccard(a: set, b: set) -> float:
    """Jaccard相似度"""
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union > 0 else 0.0


def _semantic_search(query: str) -> str | None:
    """语义搜索（兼容层）：在缓存中找最相似的查询。

    【2026-10-16】只允许"同代（generation 相同）且未过期"的条目参与匹配；实测该分支会把
    不同商品的答案判为命中，故生产路径不再调用它。
    """
    norm_q = _normalize(query)
    if not norm_q:
        return None
    q_bigrams = _bigrams(norm_q)

    best_key = None
    best_score = 0.0
    for key, entry in _cache.items():
        # 跳过过期 / 换代条目
        if _is_stale(entry):
            continue
        # 跳过没有规范化查询的条目
        cached_norm = entry.get("_norm", "")
        if not cached_norm:
            continue
        # 精确匹配直接返回
        if cached_norm == norm_q:
            return key
        # 包含关系：一个是另一个的子串，且长度差异不超过3倍
        if (cached_norm in norm_q or norm_q in cached_norm):
            shorter = min(len(cached_norm), len(norm_q))
            longer = max(len(cached_norm), len(norm_q))
            if longer <= shorter * 3:
                return key
        # 语义相似度（bigram Jaccard）
        cached_bigrams = _bigrams(cached_norm)
        score = _jaccard(q_bigrams, cached_bigrams)
        if score > best_score:
            best_score = score
            best_key = key

    if best_score >= _SEMANTIC_THRESHOLD:
        return best_key
    return None


# ────────────────────────── 对外 API ──────────────────────────

def get(query: str, context: str = "", model: str = "", allow_semantic=None) -> dict | None:
    """读缓存：先严格精确匹配，再（仅兼容层）相似度匹配。

    allow_semantic: None=沿用模块默认（兼容旧行为）；False=严格精确（生产路径用 get_exact）。
    """
    _load()
    if os.environ.get("CACHE_DISABLE") == "1":
        _stats["miss"] += 1
        _save_stats_throttled()
        return None

    # 1. 严格精确匹配（键含 规范化问句 + 上下文摘要 + 模型 + 换代指纹）
    key = _make_key(query, context, model)
    entry = _cache.get(key)
    if entry is not None:
        if _is_stale(entry):
            _cache.pop(key, None)
        else:
            _stats["exact_hit"] += 1
            if allow_semantic is False:
                _stats["strict_hit"] += 1
            _save_stats_throttled()
            out = _public(entry)
            out["_hit_kind"] = "exact"
            return out

    # 2. 相似度匹配（兼容层；生产路径传 allow_semantic=False，不会走到这里）
    use_semantic = _SEMANTIC_ENABLED if allow_semantic is None else bool(allow_semantic)
    if use_semantic and not any(kw in (query or "") for kw in _PROCESSING_KEYWORDS):
        sem_key = _semantic_search(query)
        if sem_key:
            entry = _cache.get(sem_key)
            result = _public(entry) if entry is not None else None
            if result is not None:
                _stats["semantic_hit"] += 1
                result["_semantic_hit"] = True
                # 不再回传原始问句；给指纹便于排查
                result["_semantic_source_sha"] = entry.get("_query_sha", "")
                result["_hit_kind"] = "semantic"
                if not _SEM_WARNED["done"]:
                    _SEM_WARNED["done"] = True
                    print("[cache] WARNING: legacy similarity hit served by get(); "
                          "production path uses get_exact() (CACHE_SEMANTIC=0 disables).",
                          flush=True)
                _save_stats_throttled()
                return result

    _stats["miss"] += 1
    _save_stats_throttled()
    return None


def get_exact(query: str, context: str = "", model: str = "") -> dict | None:
    """生产路径专用：只认"同一问题 + 同一上下文 + 同一模型"的完全相同请求。"""
    return get(query, context=context, model=model, allow_semantic=False)


def set(query: str, result: dict, context: str = "", model: str = ""):
    """写入缓存（默认不保存原始问句，见模块 docstring 的隐私口径）"""
    _load()
    key = _make_key(query, context, model)
    # 【隐私】只缓存"可复用"的字段。不缓存 history（里面含 system prompt 与用户原文）
    # 与 security（含输入长度/命中的注入特征，属一次性审计信息）。
    _CACHEABLE = ("reply", "tool_calls", "confidence", "elapsed_time")
    entry = {k: v for k, v in result.items() if k in _CACHEABLE}
    entry["_ts"] = time.time()
    entry["_norm"] = _normalize(query)
    entry["_query_sha"] = hashlib.sha256((query or "").encode("utf-8")).hexdigest()[:16]
    entry["_query_len"] = len(query or "")
    entry["_gen"] = _generation()
    entry["_ctx"] = context or ""
    entry["_model"] = model or ""
    if os.environ.get("CACHE_RAW_QUERY") == "1":
        entry["_raw_query"] = query
    _cache[key] = entry
    _save()


def stats() -> dict:
    """缓存统计（进程内计数 + 落盘的累计计数）

    读之前先把当前计数落盘，保证 persisted 区块与进程内计数一致（123 B 的小文件，代价可忽略）。
    """
    _load()
    _save_stats()
    now = time.time()
    valid = sum(1 for e in _cache.values() if not _is_stale(e))
    total = _stats["exact_hit"] + _stats["semantic_hit"] + _stats["miss"]
    hit_rate = (_stats["exact_hit"] + _stats["semantic_hit"]) / total if total > 0 else 0
    persisted = {}
    if _STATS_FILE.exists():
        try:
            with open(_STATS_FILE, "r", encoding="utf-8") as f:
                persisted = json.load(f)
        except Exception:
            persisted = {}
    p_total = sum(int(persisted.get(k, 0) or 0) for k in ("exact_hit", "semantic_hit", "miss"))
    p_hit = int(persisted.get("exact_hit", 0) or 0) + int(persisted.get("semantic_hit", 0) or 0)
    return {
        "total_entries": len(_cache),
        "valid_entries": valid,
        "expired_entries": len(_cache) - valid,
        "exact_hits": _stats["exact_hit"],
        "strict_hits": _stats["strict_hit"],
        "semantic_hits": _stats["semantic_hit"],
        "misses": _stats["miss"],
        "hit_rate": f"{hit_rate:.1%}",
        "semantic_threshold": _SEMANTIC_THRESHOLD,
        "semantic_enabled": _SEMANTIC_ENABLED,
        "ttl_seconds": _TTL,
        "key_schema": _KEY_SCHEMA,
        "generation": _generation(),
        "persisted": {
            "exact_hits": int(persisted.get("exact_hit", 0) or 0),
            "semantic_hits": int(persisted.get("semantic_hit", 0) or 0),
            "strict_hits": int(persisted.get("strict_hit", 0) or 0),
            "misses": int(persisted.get("miss", 0) or 0),
            "hit_rate": f"{(p_hit / p_total):.1%}" if p_total else "n/a",
            "model_calls_saved": p_hit,
        },
    }


def cache_info() -> dict:
    """缓存配置自述（排查/答辩取数用）"""
    _load()
    return {
        "file": str(_CACHE_FILE),
        "stats_file": str(_STATS_FILE),
        "key_schema": _KEY_SCHEMA,
        "generation": _generation(),
        "ttl_seconds": _TTL,
        "max_entries": _MAX_ENTRIES,
        "semantic_enabled_for_legacy_get": _SEMANTIC_ENABLED,
        "production_path": "get_exact() — exact key only",
        "disabled": os.environ.get("CACHE_DISABLE") == "1",
    }


def clear():
    """清空缓存（含计数）"""
    global _cache, _stats, _loaded
    _cache = {}
    _stats = {"exact_hit": 0, "semantic_hit": 0, "strict_hit": 0, "miss": 0}
    for p in (_CACHE_FILE, _STATS_FILE):
        try:
            if p.exists():
                os.remove(p)
        except OSError:
            pass
    _loaded = True
