"""
关盾 Agent - Gradio Web UI
老师/用户可直接打开浏览器使用，无需命令行
"""
import os
import sys
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

# 确保使用脚本所在目录作为工作目录，兼容VicroCode等平台
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import gradio as gr
import re as _re
from agent.orchestrator import chat
from agent.llm_provider import get_provider

# 检索报告导出目录
REPORT_DIR = Path(SCRIPT_DIR) / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# 解析命令行参数（兼容VicroCode自动传入的--port和--host）
parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=7860)
parser.add_argument("--host", type=str, default="0.0.0.0")
args, _ = parser.parse_known_args()

# 全局模型提供者
# 【可交付性修复 2026-10-14】缺 Key 时不再抛异常导致界面起不来，
# 改为返回占位 provider（UnavailableProvider），并在启动时打印清晰提示。
_llm = get_provider()
_MISSING_KEY = "未配置模型" in getattr(_llm, "name", "")


def _startup_banner() -> str:
    if _MISSING_KEY:
        return (
            "[启动提示] 未检测到任何 LLM API Key —— 已进入【本地检索模式】\n"
            "  · 可用：常见商品预置直答、归类决定/章注/HS编码/法规/原产地检索\n"
            "  · 不可用：需要大模型推理的开放式问答\n"
            "  配置方法：复制 .env.example 为 .env，至少填 AGNES_API_KEY 或 DASHSCOPE_API_KEY\n"
            "  （或设置环境变量 LLM_PROVIDER=ollama 走本地 Ollama）\n"
        )
    return f"[启动提示] 模型提供者：{_llm.name}\n"


print(_startup_banner())

# 用chr()避免</被解析为HTML标签
_CL = chr(60) + chr(47)


def format_reply(result: dict) -> str:
    """格式化回复内容

    【口径统一 2026-10-14】置信度行由后端 orchestrator 统一清洗，UI 不再做二次正则剥离，
    因此"界面所见"与"日志/报告所记"完全一致（体检 P5-10 修复）。
    置信度改为在此以结构化字段统一渲染一次。
    """
    reply = result.get("reply", "")
    confidence = result.get("confidence")
    elapsed = result.get("elapsed_time", 0)
    from_cache = result.get("from_cache", False)

    parts = []

    disclaimer = "⚠️ 免责声明：本工具归类结果仅供参考，不构成申报依据，最终申报责任由申报主体承担。如有争议，以海关官方裁定或预裁定为准。"
    if "免责声明" not in reply:
        reply = reply.rstrip() + "\n\n" + disclaimer
    # 去掉模型可能输出的tool_call XML标签块（function calling格式不稳定时的兜底）
    reply = _re.sub(r"<tool_call>[\s\S]*?" + _CL + r"tool_call>", "", reply)
    reply = _re.sub(r"<function=[^>]*>[\s\S]*?" + _CL + r"function>", "", reply)
    reply = _re.sub(r"<parameter=[^>]*>[\s\S]*?" + _CL + r"parameter>", "", reply)
    reply = reply.strip()

    parts.append(reply)

    # 置信度（结构化渲染，唯一一次）
    # 2026-10-18 线上修复：orchestrator 的出口收口已经写过一份「**置信度：…**」，
    # 这里若无条件再渲染一份，用户会看到两段重复（线上实测确实重复）。与免责声明同样加存在性判断。
    if confidence and "**置信度：" not in reply:
        line = f"**置信度：{confidence.get('level', '')}（{float(confidence.get('score', 0)):.0%}）**"
        if confidence.get("basis"):
            line += f" — {confidence['basis']}"
        parts.append("")
        parts.append(line)
        if confidence.get("need_human"):
            parts.append("")
            parts.append("⚠️ **建议人工复核**：置信度低于 70%，建议咨询专业报关行或向海关申请预裁定。")

    # 元信息
    meta = []
    if from_cache:
        meta.append("缓存命中")
    meta.append(f"耗时{elapsed:.1f}s")
    if meta:
        parts.append("")
        parts.append(f"_{' · '.join(meta)}_")

    return "\n".join(parts)


def build_report(result: dict, message: str) -> Path:
    """生成归类依据检索报告（md）：检索过程+引用清单+免责声明+检索时间+置信度分级

    【隐私口径 — 2026-10-14 整改】
    报告不再直接写入客户原文，默认只写"输入指纹（SHA256 前16位）+ 字符数"。
    仅当环境变量 REPORT_INCLUDE_INPUT=1 时才写入原文前 200 字（本地排查用）。
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    input_sha = hashlib.sha256((message or "").encode("utf-8")).hexdigest()[:16]
    lines = []
    lines.append("# 商品归类依据检索报告")
    lines.append("")
    lines.append(f"- 检索时间：{ts}")
    lines.append(f"- 检索商品指纹：{input_sha}（字符数 {len(message or '')}）")
    if os.environ.get("REPORT_INCLUDE_INPUT") == "1":
        lines.append(f"- 检索商品（本地调试模式，前200字）：{message[:200]}")
    lines.append(f"- 依据版本：《中华人民共和国进出口税则》（现行有效版）")
    lines.append("")
    lines.append("## 一、检索过程")
    tool_calls = result.get("tool_calls", [])
    if tool_calls:
        for i, tc in enumerate(tool_calls, 1):
            name = tc.get("name", "")
            args = tc.get("args", {})
            lines.append(f"{i}. 工具调用 `{name}`，参数：{json.dumps(args, ensure_ascii=False)}")
    else:
        lines.append("本次未触发工具调用（直接作答/追问）。")
    lines.append("")
    lines.append("## 二、引用清单")
    lines.append("")
    citations = result.get("citations") or []
    if citations:
        for i, c in enumerate(citations, 1):
            lines.append(f"{i}. 【{c.get('type', '')}】{c.get('ref', '')}")
            if c.get("title"):
                lines.append(f"   - 内容：{c['title']}")
            if c.get("snippet"):
                lines.append(f"   - 片段：{c['snippet']}")
            if c.get("source"):
                lines.append(f"   - 出处：{c['source']}")
            lines.append("")
    else:
        lines.append("本次未检索到可逐条引用的条目（未命中归类决定 / 章注 / 税目条文）。")
        lines.append("")
    lines.append("### 模型回答正文")
    lines.append("")
    lines.append(result.get("reply", ""))
    lines.append("")
    confidence = result.get("confidence")
    if confidence:
        lines.append("## 三、置信度分级")
        lines.append("")
        lines.append(f"- 置信度：**{confidence.get('level', '')}**（{confidence.get('score', 0):.0%}）")
        lines.append(f"- 依据：{confidence.get('basis', '')}")
        if confidence.get("need_human"):
            lines.append("- ⚠️ 低置信度：建议咨询专业报关行或向海关申请预裁定")
    lines.append("")
    lines.append("## 四、免责声明")
    lines.append("")
    lines.append("> ⚠️ 本工具提供归类依据检索与材料整理，结果仅供参考，不构成申报依据，最终申报责任由申报主体承担。通用AI归类准确率不能令人满意，AI给出的答案可以作为参考，但最终确定归类仍应依据《中华人民共和国进出口税则》、归类总规则和相关税则注释。如有争议，以海关官方裁定或预裁定为准。")
    lines.append("")
    fname = REPORT_DIR / f"归类依据检索报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    fname.write_text("\n".join(lines), encoding="utf-8")
    return fname


def chat_fn(message: str, history: list):
    """Gradio聊天函数（Gradio 6.x messages格式）"""
    if not message or not message.strip():
        return "", history, None

    # Snapshot taken BEFORE chat() runs: orchestrator.chat() writes into this very
    # list object in place, so the length is already stale once it returns.
    _len_before_turn = len(history)

    # history已经是messages格式：[{"role": "user"/"assistant", "content": "..."}]
    # 直接传给orchestrator，无需转换
    report_file = None
    try:
        result = chat(message, history=history if history else None, use_cache=True)
        formatted = format_reply(result)
        # 归类查询自动生成可下载检索报告
        if result.get("confidence") or result.get("tool_calls"):
            try:
                report_file = str(build_report(result, message))
            except Exception:
                report_file = None
    except Exception as e:
        formatted = f"❌ 出错了：{str(e)[:200]}\n\n请重试或检查网络连接。"

    # Gradio 6.x messages格式
    # --- history append policy (fixed 2026-10-16) --------------------------
    # agent.orchestrator.chat() appends user+assistant to the SAME list object it
    # is handed (orchestrator.py:1431 and :1576 when history is not None), and
    # this UI layer then appended the same two entries again -> from turn 2 on,
    # history grew by 4 entries per turn (measured 2 -> 6 -> 10).
    # Now one turn contributes exactly one user entry plus one assistant entry:
    # if chat() already wrote into the list, that slice is replaced; if it did
    # not (turn 1 / preset short-circuit / cache hit / rate-limited reply), the
    # two entries are appended. Net length change is always +2, and the bubbles
    # keep this UI's rendering (format_reply: confidence + disclaimer).
    history[_len_before_turn:] = [
        {"role": "user", "content": message},
        {"role": "assistant", "content": formatted},
    ]
    return "", history, report_file


def clear_chat():
    return "", []

# 构建UI
with gr.Blocks(
    title="关盾 Agent · 海关归类智能助手",
) as demo:
    gr.Markdown(
        """
        # 🛡️ 关盾 Agent · 海关归类智能助手

        输入商品名称、规格、用途等信息，自动检索海关总署归类决定、章注、品目条文，给出HS编码和归类依据。

        **支持**：归类决定库检索（1956条）、章注校验、品目条文引用、风险提示、失效决定提示

        > ⚠️ **使用须知**：本工具提供归类依据检索与材料整理，结果仅供参考，**不构成申报依据，最终申报责任由申报主体承担**。通用AI归类准确率不能令人满意，AI给出的答案可以作为参考，但最终确定归类仍应依据《中华人民共和国进出口税则》、归类总规则和相关税则注释。如有争议，以海关官方裁定或预裁定为准。
        """
    )

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(
                label="对话",
            )
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="输入商品描述，例如：不锈钢保温杯，容量500ml，带温度计...",
                    label="商品描述",
                    scale=5,
                )
                submit_btn = gr.Button("查询", variant="primary", scale=1)
            with gr.Row():
                clear_btn = gr.Button("清空对话", variant="secondary", size="sm")
                report_file = gr.File(label="📄 归类依据检索报告（自动生成，可下载）", visible=True)

        with gr.Column(scale=1):
            gr.Markdown("### 💡 使用提示")
            gr.Markdown(
                """
                - **描述越详细越好**：名称、规格、材质、用途、工作原理
                - **示例**：
                  - `不锈钢保温杯，500ml，真空双层`
                  - `笔记本电脑，14寸，i5处理器`
                  - `蓝牙耳机，入耳式，降噪`
                - **低置信度**时建议人工复核
                """
            )
            gr.Markdown("### 📊 模型状态")
            model_info = gr.Markdown(f"当前模型链：{_llm.name}")

    gr.Markdown(
        """
        <div class="footer">
        关盾 Agent v1.0 | 归类结果仅供参考，最终申报责任由申报主体承担 | 知识库：海关总署归类决定+预裁定1956条
        </div>
        """
    )

    # 事件绑定
    msg.submit(chat_fn, [msg, chatbot], [msg, chatbot, report_file])
    submit_btn.click(chat_fn, [msg, chatbot], [msg, chatbot, report_file])
    clear_btn.click(clear_chat, None, [msg, chatbot])
    clear_btn.click(lambda: None, None, report_file)


if __name__ == "__main__":
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        inbrowser=False,
        theme=gr.themes.Soft(),
    )