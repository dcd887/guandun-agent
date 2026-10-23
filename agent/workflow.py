"""
工作流引擎 — 状态机编排
把检索、章注校验、边界规则核对、格式化输出从Agent拆出
Agent只负责"意图识别+置信度评估"

状态流转：
  INIT → RETRIEVE（LLM决定调用工具）→ EXECUTE（执行工具）→ RETRIEVE（循环，最多3次）
  → FORMAT（LLM生成最终回复）→ POST_PROCESS（证据注入/失效提示/追问兜底/置信度）→ DONE
"""
import json
import time
from enum import Enum
from typing import Optional


class WorkflowState(Enum):
    """工作流状态"""
    INIT = "init"              # 初始化
    RETRIEVE = "retrieve"      # LLM检索/工具调用决策
    EXECUTE = "execute"        # 执行工具
    FORMAT = "format"          # LLM格式化输出
    POST_PROCESS = "post"      # 后处理（证据/置信度/免责声明）
    DONE = "done"              # 完成
    ERROR = "error"            # 错误


class WorkflowEngine:
    """
    工作流引擎
    封装工具调用循环和后处理，与orchestrator解耦
    """

    def __init__(self, llm_provider, tools, execute_tool_fn,
                 max_iterations: int = 3, verbose: bool = False):
        self.llm = llm_provider
        self.tools = tools
        self.execute_tool = execute_tool_fn
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.state = WorkflowState.INIT
        self.tool_calls_log = []
        self.history = []
        self.start_time = 0

    def _call_llm_with_retry(self, messages: list, max_retries: int = 3) -> dict:
        """调用LLM，带空回复重试"""
        for retry in range(max_retries):
            try:
                result = self.llm.chat(
                    messages=messages,
                    tools=self.tools,
                    temperature=0.3,
                    max_tokens=800,
                    stop=["\n\n用户：", "\n\nHuman:"],
                )
                content = result.get("content", "")
                tool_calls = result.get("tool_calls", [])
                if not content and not tool_calls:
                    if self.verbose:
                        print(f"  [空回复] 第{retry+1}次重试...")
                    time.sleep(1)
                    continue
                return result
            except Exception as e:
                if self.verbose:
                    print(f"  [LLM错误] {e}")
                if retry < max_retries - 1:
                    time.sleep(1)
                    continue
                raise
        return {"content": "", "tool_calls": []}

    def _execute_tool_calls(self, tool_calls: list) -> list:
        """执行工具调用，返回tool message列表"""
        tool_messages = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                tc_id = tc.get("id", "")
                tool_name = tc.get("function", {}).get("name", "")
                tool_args_str = tc.get("function", {}).get("arguments", "{}")
            else:
                tc_id = tc.id
                tool_name = tc.function.name
                tool_args_str = tc.function.arguments

            tool_args = json.loads(tool_args_str) if tool_args_str else {}

            if self.verbose:
                print(f"  [工具调用] {tool_name}({json.dumps(tool_args, ensure_ascii=False)})")

            tool_result = self.execute_tool(tool_name, tool_args)
            self.tool_calls_log.append({
                "name": tool_name,
                "args": tool_args,
                "result": tool_result,
            })

            tool_messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": tool_result,
            })

        return tool_messages

    def run(self, user_message: str, system_prompt: str,
            post_process_fn=None) -> dict:
        """
        执行完整工作流

        Args:
            user_message: 用户输入
            system_prompt: 系统提示词
            post_process_fn: 后处理函数 (reply, tool_calls_log, user_message) -> (reply, confidence)

        Returns:
            {"reply": str, "tool_calls": list, "history": list, "elapsed_time": float, "confidence": dict}
        """
        self.start_time = time.time()
        self.tool_calls_log = []
        self.state = WorkflowState.INIT

        # INIT: 构建历史
        self.history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        # RETRIEVE → EXECUTE 循环（最多max_iterations次）
        for iteration in range(self.max_iterations):
            self.state = WorkflowState.RETRIEVE
            if self.verbose:
                print(f"  [迭代 {iteration+1}/{self.max_iterations}] 状态={self.state.value}")

            try:
                result = self._call_llm_with_retry(self.history)
            except Exception as e:
                self.state = WorkflowState.ERROR
                elapsed = round(time.time() - self.start_time, 2)
                return {
                    "reply": f"API调用失败: {e}",
                    "tool_calls": self.tool_calls_log,
                    "history": self.history,
                    "elapsed_time": elapsed,
                    "confidence": None,
                    "error": str(e),
                }

            message_content = result.get("content", "")
            tool_calls = result.get("tool_calls", [])

            if self.verbose:
                print(f"  [迭代 {iteration+1}] content={repr(message_content)[:80]}, tools={len(tool_calls)}")

            # 如果LLM选择调用工具 → EXECUTE状态
            if tool_calls:
                self.state = WorkflowState.EXECUTE
                self.history.append({
                    "role": "assistant",
                    "content": message_content or "",
                    "tool_calls": tool_calls,
                })

                tool_messages = self._execute_tool_calls(tool_calls)
                self.history.extend(tool_messages)
                continue  # 回到RETRIEVE

            # LLM直接回复 → FORMAT状态
            self.state = WorkflowState.FORMAT
            reply = message_content or ""

            # POST_PROCESS: 后处理
            self.state = WorkflowState.POST_PROCESS
            confidence = None
            if post_process_fn:
                reply, confidence = post_process_fn(reply, self.tool_calls_log, user_message)

            self.history.append({"role": "assistant", "content": reply})
            elapsed = round(time.time() - self.start_time, 2)
            self.state = WorkflowState.DONE

            return {
                "reply": reply,
                "tool_calls": self.tool_calls_log,
                "history": self.history,
                "elapsed_time": elapsed,
                "confidence": confidence,
            }

        # 超过最大迭代次数 → 强制FORMAT
        if self.verbose:
            print(f"  [迭代上限] 已达{self.max_iterations}次，强制生成总结")
        self.state = WorkflowState.FORMAT
        self.history.append({
            "role": "user",
            "content": "请根据以上工具查询结果，直接给出最终的归类结论和建议，不要再调用工具。",
        })

        reply = ""
        for final_retry in range(3):
            try:
                result = self.llm.chat(
                    messages=self.history,
                    temperature=0.3,
                    max_tokens=1000,
                )
                reply = result.get("content", "")
                if reply.strip():
                    break
            except Exception as e:
                if self.verbose:
                    print(f"  [总结重试] {final_retry+1}: {e}")
                time.sleep(1)

        # POST_PROCESS
        self.state = WorkflowState.POST_PROCESS
        confidence = None
        if post_process_fn:
            reply, confidence = post_process_fn(reply, self.tool_calls_log, user_message)

        self.history.append({"role": "assistant", "content": reply})
        elapsed = round(time.time() - self.start_time, 2)
        self.state = WorkflowState.DONE

        return {
            "reply": reply,
            "tool_calls": self.tool_calls_log,
            "history": self.history,
            "elapsed_time": elapsed,
            "confidence": confidence,
        }
