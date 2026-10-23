"""
海关合规副驾 — CLI入口
用法: python -m agent.main
"""
import sys
from agent.orchestrator import chat


def print_banner():
    print("=" * 60)
    print("  🏛️  海关合规副驾 (Customs Compliance Agent) v0.1")
    print("=" * 60)
    print("  功能: HS编码查询 | 稽查风险扫描 | 法规查询")
    print("  输入 'quit' 或 'exit' 退出")
    print("  输入 'help' 查看示例")
    print("=" * 60)
    print()


def print_help():
    print("\n📋 示例问题:")
    print("  1. 我要进口纯棉T恤，HS编码是什么？")
    print("  2. 笔记本电脑归哪个税号？")
    print("  3. 我们公司低价从关联公司进口，有什么稽查风险？")
    print("  4. 特许权使用费需要计入完税价格吗？")
    print("  5. 海关稽查条例里关于主动披露的规定？")
    print("  6. 原产地规则里实质性改变是什么意思？")
    print()


def main():
    print_banner()
    history = None

    while True:
        try:
            user_input = input("👤 您: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("\n再见！")
            break
        if user_input.lower() == "help":
            print_help()
            continue

        print("🤖 Agent: 思考中...", end="\r", flush=True)
        try:
            result = chat(user_input, history=history, verbose=False)
            history = result["history"]

            # 清除"思考中"（用足够多的空格）
            print(" " * 40, end="\r")

            # 显示回复
            print(f"🤖 Agent: {result['reply']}")

            # 显示工具调用和耗时（分隔线突出）
            info_parts = []
            if result["tool_calls"]:
                tool_names = [tc["name"] for tc in result["tool_calls"]]
                info_parts.append(f"工具: {', '.join(tool_names)}")
            elapsed = result.get("elapsed_time", 0)
            info_parts.append(f"耗时: {elapsed:.1f}s")
            print(f"   ── {' | '.join(info_parts)} ──")
            print()

        except Exception as e:
            print(" " * 20, end="\r")
            print(f"❌ 出错: {str(e)}")
            print()


if __name__ == "__main__":
    main()
