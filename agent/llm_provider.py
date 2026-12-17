"""
模型抽象层 — 多模型降级链 + RPM限制

【2026-10-14 口径修正】实际 `get_provider(LLM_PROVIDER=multimodel)` 的尝试顺序（以源码为准）：
  1. agnes-2.5-flash                              （AGNES_API_KEY，境内，RPM 限 10（2026-09-23 起官方免费档从 20 下调至 10））
  2. THUDM/GLM-Z1-9B-0414                         （SILICONFLOW_API_KEY，境内，超时 120s）
  3. qwen-turbo                                   （DASHSCOPE_API_KEY，境内）
  4. glm-4.7-flash                                （GLM_API_KEY，境内）
  5. kimi-k3 → deepseek-v4-flash-0731 → qwen-flash（DASHSCOPE_API_KEY，境内兜底）
每个模型最多尝试 2 次；全部失败才抛异常。缺 Key 时返回 UnavailableProvider（不崩溃）。
（旧 docstring 写的备选链 qwen3.8-27b → … → qwen3.8-flash 与实际代码不一致，已按代码更正。）
"""
import os
import re
import json
import time
import threading
from typing import Optional



# ===== 文本式函数调用的兜底解析（2026-10-30 补）=====
# 部分模型在 OpenAI 兼容模式下不支持原生 tool_calls，会把调用写成标签文本：
#   <tool_call> <function=search_hs_code> <parameter=query> 塑料制手套 </parameter> </function> </tool_call>
# 若不适配，这段标签会原样漏进用户看到的回复里。
_TEXT_TC_RE = re.compile(r"<tool_call>\s*<function=([^<>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_TEXT_PARAM_RE = re.compile(r"<parameter=([^<>\n]+)>(.*?)</parameter>", re.S)


def absorb_text_tool_calls(content, tool_calls):
    """把正文里的文本式函数调用解析成结构化 tool_calls，并从正文中剥掉。

    只在正文确实含有该标签时生效；解析出的调用追加在原生调用之后。
    返回 (清洗后的正文, 合并后的 tool_calls)。
    """
    text = content or ""
    if "<tool_call>" not in text:
        return text, tool_calls
    found = _TEXT_TC_RE.findall(text)
    if not found:
        return text, tool_calls
    merged = list(tool_calls)
    for name, body in found:
        args = {}
        for m in _TEXT_PARAM_RE.finditer(body):
            args[m.group(1).strip()] = m.group(2).strip()
        merged.append({
            "id": "",
            "type": "function",
            "function": {"name": name.strip(), "arguments": json.dumps(args, ensure_ascii=False)},
        })
    cleaned = _TEXT_TC_RE.sub("", text).strip()
    return cleaned, merged


class LLMProvider:
    """LLM提供者基类"""

    def chat(self, messages: list[dict], tools: list[dict] = None,
             temperature: float = 0.3, max_tokens: int = 2000,
             stop: list[str] = None) -> dict:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return self.__class__.__name__


class OpenAICompatibleProvider(LLMProvider):
    """通用OpenAI兼容API提供者"""

    def __init__(self, api_key: str, model: str, base_url: str,
                 timeout: int = 60, label: str = ""):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.label = label or model

    def chat(self, messages: list[dict], tools: list[dict] = None,
             temperature: float = 0.3, max_tokens: int = 2000,
             stop: list[str] = None) -> dict:
        import requests

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if stop:
            payload["stop"] = stop

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise Exception(f"API错误 {self.label}: {resp.status_code} - {resp.text[:200]}")

        data = resp.json()
        message = data["choices"][0]["message"]

        tool_calls = []
        for tc in message.get("tool_calls", []):
            tool_calls.append({
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                },
            })

        content, tool_calls = absorb_text_tool_calls(message.get("content", ""), tool_calls)
        return {
            "content": content,
            "tool_calls": tool_calls,
        }

    @property
    def name(self) -> str:
        return self.label


class RateLimiter:
    """RPM限制器 — 控制每分钟请求数"""

    def __init__(self, rpm: int = 10):
        self.rpm = rpm
        self.interval = 60.0 / rpm
        self._lock = threading.Lock()
        self._last_request = 0.0

    def wait(self):
        """等待直到可以发起下一个请求"""
        with self._lock:
            now = time.time()
            elapsed = now - self._last_request
            if elapsed < self.interval:
                time.sleep(self.interval - elapsed)
            self._last_request = time.time()


class UnavailableProvider(LLMProvider):
    """
    未配置任何 API Key 时的占位 provider。

    目的：**启动不再因缺 Key 直接崩**（旧实现 `get_provider()` 抛异常，
    `app.py:33` 是模块级调用，导致 Gradio 界面根本起不来）。
    此时仍可用：预置表短路（常见商品直接给结论）、关键词/章注/法规/原产地检索类工具；
    只有真正需要 LLM 推理的步骤会抛这条清晰错误。
    """

    def __init__(self, reason: str):
        self.reason = reason

    @property
    def name(self) -> str:
        return "未配置模型（仅本地检索模式）"

    def chat(self, messages: list[dict], tools: list[dict] = None,
             temperature: float = 0.3, max_tokens: int = 2000,
             stop: list[str] = None) -> dict:
        raise Exception(self.reason)


class MultiModelProvider(LLMProvider):
    """
    多模型降级提供者
    主模型失败/超时 → 依次尝试备选模型
    主模型恢复检测：降级后定期探测主模型，恢复自动切回
    """

    def __init__(self, providers: list[OpenAICompatibleProvider],
                 rate_limiter: RateLimiter = None,
                 primary_retry_interval: int = 300):
        self.providers = providers
        self.rate_limiter = rate_limiter
        self._stats = {p.name: {"success": 0, "fail": 0} for p in providers}
        # 主模型恢复检测
        self._primary_failed_at = 0.0  # 主模型最近一次失败时间
        self._primary_retry_interval = primary_retry_interval  # 探测间隔（秒），默认5分钟
        self._primary_probe_count = 0  # 探测次数统计

    def _should_probe_primary(self) -> bool:
        """判断是否应该探测主模型是否恢复"""
        if self._primary_failed_at == 0.0:
            return False  # 主模型没失败过，不需要探测
        elapsed = time.time() - self._primary_failed_at
        return elapsed >= self._primary_retry_interval

    def _try_primary(self, messages, tools, temperature, max_tokens, stop):
        """尝试主模型，成功则重置失败状态"""
        provider = self.providers[0]
        try:
            if self.rate_limiter:
                self.rate_limiter.wait()
            result = provider.chat(messages, tools, temperature, max_tokens, stop)
            # 主模型恢复了
            self._stats[provider.name]["success"] += 1
            self._primary_failed_at = 0.0
            self._primary_probe_count += 1
            print(f"  [恢复检测] 主模型{provider.name}已恢复，切回主模型（探测第{self._primary_probe_count}次）")
            return result
        except Exception as e:
            # 主模型仍未恢复
            self._primary_failed_at = time.time()  # 重置探测计时
            print(f"  [恢复检测] 主模型{provider.name}仍未恢复: {str(e)[:60]}")
            return None

    def chat(self, messages: list[dict], tools: list[dict] = None,
             temperature: float = 0.3, max_tokens: int = 2000,
             stop: list[str] = None) -> dict:
        # 主模型恢复检测：如果主模型失败过且到了探测间隔，先试主模型
        if len(self.providers) > 1 and self._should_probe_primary():
            result = self._try_primary(messages, tools, temperature, max_tokens, stop)
            if result is not None:
                return result

        errors = []
        for i, provider in enumerate(self.providers):
            # 每个模型最多尝试2次（第1次失败后重试1次）
            for attempt in range(2):
                try:
                    # 主模型（第一个）受RPM限制
                    if i == 0 and self.rate_limiter:
                        self.rate_limiter.wait()

                    result = provider.chat(messages, tools, temperature, max_tokens, stop)
                    self._stats[provider.name]["success"] += 1
                    if i > 0:
                        print(f"  [降级] 使用备选模型: {provider.name}")
                    if attempt > 0:
                        print(f"  [重试] {provider.name} 第{attempt+1}次尝试成功")
                    return result
                except Exception as e:
                    err_str = str(e)[:80]
                    # 只有超时或连接错误才重试，403/401等不重试
                    is_retryable = any(k in err_str.lower() for k in ['timeout', 'timed out', 'connection', '502', '503', '504', 'read timed out'])
                    if attempt == 0 and is_retryable:
                        print(f"  [重试] {provider.name} 失败({err_str})，第2次尝试...")
                        time.sleep(1)
                        continue
                    self._stats[provider.name]["fail"] += 1
                    # 主模型失败，记录时间用于恢复检测
                    if i == 0:
                        self._primary_failed_at = time.time()
                        print(f"  [主模型失败] {provider.name}: {err_str}，已记录，{self._primary_retry_interval}秒后探测恢复")
                    errors.append(f"{provider.name}: {e}")
                    print(f"  [模型失败] {provider.name}: {err_str}")
                    break

        raise Exception(f"所有模型均失败: {'; '.join(errors)}")

    @property
    def name(self) -> str:
        return f"MultiModel({self.providers[0].name}+{len(self.providers)-1}备)"

    @property
    def stats(self) -> dict:
        return dict(self._stats)


class OllamaProvider(LLMProvider):
    """本地Ollama提供者"""

    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def chat(self, messages: list[dict], tools: list[dict] = None,
             temperature: float = 0.3, max_tokens: int = 2000) -> dict:
        import requests

        ollama_tools = None
        if tools:
            ollama_tools = []
            for t in tools:
                if t.get("type") == "function":
                    ollama_tools.append({"type": "function", "function": t["function"]})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if ollama_tools:
            payload["tools"] = ollama_tools

        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        message = data.get("message", {})
        tool_calls = []
        for tc in message.get("tool_calls", []):
            tool_calls.append({
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": json.dumps(tc["function"]["arguments"], ensure_ascii=False),
                },
            })

        content, tool_calls = absorb_text_tool_calls(message.get("content", ""), tool_calls)
        return {"content": content, "tool_calls": tool_calls}

    @property
    def name(self) -> str:
        return f"Ollama({self.model})"


def _read_env_key(key_name: str) -> str:
    """从环境变量 / 用户目录密钥库 / 项目 .env 依次读取 key"""
    val = os.environ.get(key_name, "")
    if val:
        return val
    candidates = [
        os.path.expanduser(r"C:\Users\kjds\.dsh\secrets\guandun.env"),
        os.path.join(os.path.dirname(__file__), "..", ".env"),
    ]
    for env_path in candidates:
        if not os.path.exists(env_path):
            continue
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(f"{key_name}="):
                    got = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
                    if got:
                        return got
    return ""

def get_international_provider() -> LLMProvider:
    """
    国际版模型链 — 全部使用境外API，不经过中国境内服务器
    主模型: agnes-2.5-flash (新加坡, 国际站, 免费无限量)
    备选: Groq Llama 3.1 70B (美国, 免费额度) → OpenRouter (美国, 聚合)
    """
    agnes_key = _read_env_key("AGNES_API_KEY")
    groq_key = _read_env_key("GROQ_API_KEY")
    openrouter_key = _read_env_key("OPENROUTER_API_KEY")

    providers = []

    # 1. 主模型: agnes-2.5-flash (新加坡, 国际站, 免费无限量)
    if agnes_key:
        providers.append(OpenAICompatibleProvider(
            api_key=agnes_key,
            model="agnes-3.0-flash",
            base_url="https://apihub.agnes-ai.com/v1",  # 国际站
            timeout=45,
            label="agnes-3.0-flash",
        ))

    # 2. 备选1: Groq Llama 3.1 70B (美国, 免费额度大, 速度快)
    if groq_key:
        providers.append(OpenAICompatibleProvider(
            api_key=groq_key,
            model="llama-3.1-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            timeout=30,
            label="groq-llama-3.1-70b",
        ))

    # 3. 备选2: OpenRouter (美国, 聚合平台, 有免费模型)
    if openrouter_key:
        providers.append(OpenAICompatibleProvider(
            api_key=openrouter_key,
            model="meta-llama/llama-3.2-3b-instruct:free",
            base_url="https://openrouter.ai/api/v1",
            timeout=60,
            label="openrouter-llama-3.2-3b",
        ))

    if not providers:
        raise Exception(
            "国际版未配置任何API Key。请设置至少一个: "
            "AGNES_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY"
        )

    # agnes的RPM限制: 10 RPM（官方免费档，2026-09-23 起）
    rate_limiter = RateLimiter(rpm=10) if agnes_key else None

    return MultiModelProvider(providers, rate_limiter=rate_limiter)


def get_provider() -> LLMProvider:
    """
    根据环境变量获取LLM提供者
    LLM_PROVIDER=international → 国际版模型链（境外API，用于RapidAPI上架）
    LLM_PROVIDER=ollama → 本地Ollama
    LLM_PROVIDER=single → 单模型模式
    默认 → 国内版多模型降级链
    """
    provider_type = os.environ.get("LLM_PROVIDER", "multimodel").lower()

    if provider_type in ("international", "intl", "global"):
        return get_international_provider()

    if provider_type == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        return OllamaProvider(model=model)

    if provider_type == "single":
        # 单模型模式（兼容旧配置）
        api_key = _read_env_key("DASHSCOPE_API_KEY")
        model = os.environ.get("LLM_MODEL", "qwen-turbo")
        return OpenAICompatibleProvider(
            api_key=api_key, model=model,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            label=model,
        )

    # 默认: 多模型降级链
    agnes_key = _read_env_key("AGNES_API_KEY")
    glm_key = _read_env_key("GLM_API_KEY")
    dashscope_key = _read_env_key("DASHSCOPE_API_KEY")

    providers = []

    # 1. 主模型: agnes-2.5-flash (免费无限量, RPM限制15)
    if agnes_key:
        providers.append(OpenAICompatibleProvider(
            api_key=agnes_key,
            model="agnes-3.0-flash",
            base_url="https://apihub.agnes-ai.cn/v1",
            timeout=45,
            label="agnes-3.0-flash",
        ))

    # 2. 硅基流动免费推理模型 GLM-Z1-9B-0414
    #    实测2026-09-29: 3/3稳定(2.7-3.9s), 候选终审选对9617.0090; 免费额度模型
    #    2026-09-29晚: agent长prompt下45s易首超, 调至120s
    sf_key = _read_env_key("SILICONFLOW_API_KEY")
    if sf_key:
        providers.append(OpenAICompatibleProvider(
            api_key=sf_key,
            model="THUDM/GLM-Z1-9B-0414",
            base_url="https://api.siliconflow.cn/v1",
            timeout=120,
            label="THUDM/GLM-Z1-9B-0414",
        ))

    # 3. 第三备选: qwen-turbo (阿里云百炼, 实测0.5s极快, 0.3/0.15元每百万token)
    #    —— DeepSeek V4.1 Flash 额度告急后的主力替代（2026-09-29 实测可用）
    if dashscope_key:
        providers.append(OpenAICompatibleProvider(
            api_key=dashscope_key,
            model="qwen-flash",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            timeout=60,
            label="qwen-flash",
        ))

    # 4. 智谱 glm-4.7-flash 已于 2026-12 下架；账号内 glm-5.x 属推理模型，
    #    小 max_tokens 下只吐 reasoning 不吐 content（实测 200 但空回复），默认不启用。
    if glm_key and os.environ.get("USE_GLM") == "1":
        providers.append(OpenAICompatibleProvider(
            api_key=glm_key,
            model="glm-4.7-flash",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            timeout=60,
            label="glm-4.7-flash",
        ))

    # 5. 后续备选模型链 (阿里云百炼) —— 2026-09-29 实测可用性排序
    if dashscope_key:
        # 2026-12-12 实测：kimi-k3 / deepseek-v4-flash-0731 免费额度已耗尽（403），
        # 换成下面三个仍在免费额度内的模型
        fallback_models = [
            "deepseek-v4.1-flash",
            "qwen-plus",
            "qwen4-max",
        ]
        for m in fallback_models:
            providers.append(OpenAICompatibleProvider(
                api_key=dashscope_key,
                model=m,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                timeout=60,
                label=m,
            ))

    if not providers:
        # 不抛异常导致整个应用启动崩溃（第4层"最小权限"之外的可交付性要求）：
        # 返回占位 provider，真正的报错推迟到第一次调用 LLM 时。
        # 纯检索类功能（预置短路、关键词/章注/法规/原产地查询）在无 Key 时仍可用。
        return UnavailableProvider(
            "未配置任何API Key：请设置 AGNES_API_KEY / DASHSCOPE_API_KEY / "
            "SILICONFLOW_API_KEY / GLM_API_KEY 之一（可复制 .env.example 为 .env）"
        )

    # 主模型agnes有RPM限制10
    rate_limiter = RateLimiter(rpm=10)

    return MultiModelProvider(providers, rate_limiter=rate_limiter)


if __name__ == "__main__":
    provider = get_provider()
    print(f"当前提供者: {provider.name}")
    if isinstance(provider, MultiModelProvider):
        print(f"模型链: {[p.name for p in provider.providers]}")
        print(f"RPM限制: {provider.rate_limiter.rpm if provider.rate_limiter else '无'}")
