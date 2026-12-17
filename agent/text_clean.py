# -*- coding: utf-8 -*-
"""结论出口的文本清理（2026-10-18 线上体验修复）。

线上实测发现：模型自己会在正文里写「📚 参考依据 / 置信度 / 建议人工复核 / 免责声明」，
而 orchestrator 的「出口收口」又会按同一套结构再追加一遍 → 用户看到**整段重复两遍**。

本模块只做一件事：在收口**追加之前**，先把正文里已有的这些尾块剥掉。
它是纯函数、无依赖、不改任何判定逻辑，因此不需要重跑 146 题库。
"""
import re

# 逐类剥离：参考依据行 / 置信度段 / 建议人工复核段 / 免责声明段 / 缓存耗时行
_PATTERNS = [
    # 📚 **参考依据**：xxxx（可能带后续折行）
    re.compile(r"[ \t]*📚[ \t]*\*\*参考依据\*\*[^\n]*(?:\n(?!\n|[ \t]*(?:📚|⚠️|-{3,}|\*\*置信度))[^\n]*)*"),
    # --- 之后的「置信度：…」整段，直到下一个 --- 或文末
    re.compile(r"\n[ \t]*-{3,}[ \t]*\n[ \t]*\*\*置信度[：:][\s\S]*?(?=\n[ \t]*-{3,}[ \t]*\n|\Z)"),
    # 单独出现、没有 --- 包的「**置信度：…**」行
    re.compile(r"\n[ \t]*\*\*置信度[：:][^\n]*"),
    # 裸写的「置信度：高/中/低…」行（模型常见写法，不带加粗、也没被 --- 包住）
    re.compile(r"\n[ \t]*\*{0,2}置信度[：:][ \t]*(?:高|中|低)[^\n]*"),
    # ⚠️ **建议人工复核**：…（含其后的“建议：1）…”折行）
    re.compile(r"\n[ \t]*⚠️[ \t]*\*\*建议人工复核\*\*[^\n]*(?:\n(?!\n|[ \t]*(?:⚠️|-{3,}|\*\*))[^\n]*)*"),
    # ⚠️ **免责声明**：…
    re.compile(r"\n[ \t]*⚠️[ \t]*\*\*免责声明\*\*[^\n]*(?:\n(?!\n|[ \t]*(?:⚠️|-{3,}|\*\*))[^\n]*)*"),
    # _缓存命中 · 耗时4.0s_
    re.compile(r"\n[ \t]*_[^_\n]*(?:缓存命中|耗时)[^_\n]*_[ \t]*"),
]

# 拒答句式：这类回复不该被挂上“归类结论”的尾块（线上实测：问天气也被追加了归类依据）
_REFUSAL_RE = re.compile(r"(无法提供|不能提供|无法查询|不便提供|我是海关合规助手|不属于我(?:的)?(?:服务)?范围)")


def strip_redundant_footer(text: str) -> str:
    """剥掉模型自己写的结论尾块（参考依据/置信度/建议人工复核/免责声明/缓存行）。"""
    if not text:
        return text or ""
    out = text
    for _ in range(6):                      # 重复两遍时要跑多轮才能剥干净
        before = out
        for pat in _PATTERNS:
            out = pat.sub("", out)
        out = re.sub(r"\n{3,}", "\n\n", out).rstrip()
        if out == before:
            break
    return out


def looks_like_refusal(text: str) -> bool:
    """回复是否属于“这不是我能答的/我不提供该信息”的拒答。"""
    return bool(_REFUSAL_RE.search(text or ""))

# ── 出口归一化（2026-10-18）────────────────────────────────────────────
# 收口里有多条路径各自会追加「参考依据」与「置信度」，同一条回复走两条路径就会重复。
# 这里不比“谁追加的”，只保证**同类尾块在最终文本里只留最后一份**（参考依据按行去重后合并）。
_BLOCK_PATTERNS = {
    "conf": re.compile(r"\n?[ \t]*-{3,}[ \t]*\n[ \t]*\*\*置信度[：:][\s\S]*?(?=\n[ \t]*-{3,}[ \t]*\n[ \t]*⚠️|\n[ \t]*⚠️[ \t]*\*\*免责声明|\Z)"),
    "manual": re.compile(r"\n?[ \t]*⚠️[ \t]*\*\*建议人工复核\*\*[^\n]*(?:\n(?!\n|[ \t]*(?:⚠️|-{3,}))[^\n]*)*"),
    "disc": re.compile(r"\n?[ \t]*-{3,}[ \t]*\n[ \t]*⚠️[ \t]*\*\*免责声明\*\*[^\n]*"),
}


def _keep_last(pattern, text):
    ms = list(pattern.finditer(text))
    if len(ms) <= 1:
        return text
    out = text
    for m in reversed(ms[:-1]):
        out = out[:m.start()] + out[m.end():]
    return out


def normalize_footer(text: str) -> str:
    """同一类尾块只保留最后一份；「📚 参考依据」按行去重（保留不同依据，合并成一段）。"""
    if not text:
        return text or ""
    out = text
    for pat in _BLOCK_PATTERNS.values():
        out = _keep_last(pat, out)
    # 📚 参考依据：去重（同文只留一条），并把多条合并到最后一个位置之前
    lines = out.split("\n")
    refs, ref_idx = [], []
    for i, ln in enumerate(lines):
        if "📚" in ln and "参考依据" in ln:
            refs.append(ln.strip())
            ref_idx.append(i)
    if len(ref_idx) > 1:
        uniq = []
        for r in refs:
            if r not in uniq:
                uniq.append(r)
        for i in reversed(ref_idx):
            del lines[i]
        insert_at = ref_idx[0]
        for k, r in enumerate(uniq[:1]):          # 只留一条合并行
            lines.insert(insert_at + k, r)
        if len(uniq) > 1:                          # 不同依据：在合并行里追加
            lines[insert_at] = uniq[0] + "".join("；" + u.split("参考依据**：")[-1] for u in uniq[1:])
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).rstrip()