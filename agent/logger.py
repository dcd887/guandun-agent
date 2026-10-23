"""
可追溯日志模块
记录每次Agent调用的输入指纹、模型、输出、证据来源、置信度、耗时、Agent ID
按日期存文件，出问题能定位

【隐私口径 — 2026-10-14 整改】
默认 **不落盘客户输入原文**：只写
  - input_sha256 : 原文 SHA256 前 16 位（同一个问题可跨日志对齐，但不可反推）
  - input_length : 原文字符数
  - input_preview: 仅当设置环境变量 LOG_INPUT_PREVIEW=1 时写入（前 40 字，便于本地排查）
回复也只写长度与前 200 字预览（不写全文）。
"""
import hashlib
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Agent独立ID（每次启动生成一个会话ID）
AGENT_SESSION_ID = str(uuid.uuid4())[:8]


def _input_fingerprint(text: str) -> dict:
    """把客户输入变成可对齐但不可读的指纹。默认不含原文。"""
    raw = text or ""
    fp = {
        "input_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
        "input_length": len(raw),
    }
    if os.environ.get("LOG_INPUT_PREVIEW") == "1":
        fp["input_preview"] = raw[:40]
    return fp


def _today_log_file() -> Path:
    """获取今天的日志文件路径"""
    today = datetime.now().strftime("%Y%m%d")
    return LOG_DIR / f"agent_trace_{today}.jsonl"


def log_call(
    user_input: str,
    model_used: str,
    reply: str,
    tool_calls: list,
    confidence: dict,
    elapsed_time: float,
    from_cache: bool = False,
    error: str = None,
    security: dict = None,
) -> str:
    """
    记录一次Agent调用的完整追溯信息
    返回调用ID（call_id）
    """
    call_id = str(uuid.uuid4())[:12]
    timestamp = datetime.now().isoformat()

    # 提取证据来源（从工具调用结果中提取决定编号/章注/法规）
    evidence_sources = []
    for tc in tool_calls:
        name = tc.get("name", "")
        result_str = tc.get("result", "{}")
        try:
            result = json.loads(result_str) if isinstance(result_str, str) else result_str
        except (json.JSONDecodeError, TypeError):
            result = {}

        if name == "search_classification_decision":
            decisions = result.get("results", [])
            for d in decisions:
                evidence_sources.append({
                    "type": "归类决定",
                    "id": d.get("decision_id", d.get("编号", "")),
                    "hs_code": d.get("hs_code", d.get("税则号列", "")),
                })
        elif name == "search_chapter_notes":
            notes = result.get("results", [])
            for n in notes:
                evidence_sources.append({
                    "type": "章注/品目注释",
                    "chapter": n.get("chapter", n.get("章", "")),
                    "note": str(n.get("note", n.get("注释", "")))[:50],
                })
        elif name == "search_regulation":
            regs = result.get("results", [])
            for r in regs:
                evidence_sources.append({
                    "type": "法规",
                    "name": r.get("name", r.get("法规名称", "")),
                    "article": r.get("article", r.get("条款", "")),
                })
        elif name == "search_boundary_rules":
            rules = result.get("results", [])
            for r in rules:
                evidence_sources.append({
                    "type": "边界规则",
                    "topic": r.get("topic", ""),
                })

    log_entry = {
        "call_id": call_id,
        "agent_session_id": AGENT_SESSION_ID,
        "timestamp": timestamp,
        "model_used": model_used,
        "reply_length": len(reply),
        "reply_preview": reply[:200],
        "tool_calls_count": len(tool_calls),
        "tool_names": [tc.get("name", "") for tc in tool_calls],
        "evidence_sources": evidence_sources,
        "evidence_count": len(evidence_sources),
        "confidence": confidence,
        "elapsed_time": round(elapsed_time, 2),
        "from_cache": from_cache,
        "error": error,
    }
    # 客户输入默认脱敏（指纹 + 长度），不落盘原文
    log_entry.update(_input_fingerprint(user_input))
    # 安全事件（6层防御的第6层：安全日志）
    if security:
        log_entry["security"] = security

    # 追加写入JSONL文件
    try:
        with open(_today_log_file(), "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[日志写入失败] {e}")

    return call_id


def get_today_stats() -> dict:
    """获取今日调用统计"""
    log_file = _today_log_file()
    if not log_file.exists():
        return {"total_calls": 0, "cache_hits": 0, "errors": 0, "avg_time": 0}

    total = 0
    cache_hits = 0
    errors = 0
    total_time = 0
    evidence_covered = 0

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                total += 1
                if entry.get("from_cache"):
                    cache_hits += 1
                if entry.get("error"):
                    errors += 1
                total_time += entry.get("elapsed_time", 0)
                if entry.get("evidence_count", 0) > 0:
                    evidence_covered += 1
            except json.JSONDecodeError:
                continue

    return {
        "total_calls": total,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / total * 100, 1) if total > 0 else 0,
        "errors": errors,
        "avg_time": round(total_time / total, 2) if total > 0 else 0,
        "evidence_coverage": round(evidence_covered / total * 100, 1) if total > 0 else 0,
    }


if __name__ == "__main__":
    # 自测
    call_id = log_call(
        user_input="测试日志",
        model_used="agnes-2.5-flash",
        reply="这是测试回复",
        tool_calls=[],
        confidence={"level": "高", "score": 0.9},
        elapsed_time=1.23,
    )
    print(f"日志写入成功，call_id={call_id}")
    print(f"今日统计: {get_today_stats()}")
