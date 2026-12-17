"""
Code Execution 工具（沙箱）

设计目标：让 Agent 用「代码执行」算数字，而不是让模型心算或编数。
对应 JD 四能力里的第四项 Code Execution。

两条路径：
  1. execute_python(code) —— 通用沙箱，跑一段受限 Python，返回 stdout
  2. calc_duty(...)       —— 领域封装：按税则算关税 + 增值税 + 消费税

沙箱约束（三道）：
  · 白名单 import（json / math / decimal / datetime / re）
  · 禁用危险内建（open / eval / exec / __import__ / input）
  · subprocess 限时 3 秒 + -I 隔离模式；无 subprocess 时降级为受限 exec

已知限制（如实记录，不隐瞒）：
  · 降级 exec 模式下沙箱弱（同进程），只防误用不防恶意
  · 税则表按 hs_code 前 8 位查，4 位章级命中时按章均税率估算并标注
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"

# ---------------------------------------------------------------- 数据

_TARIFF: dict[str, dict] | None = None


def _load_tariff() -> dict[str, dict]:
    """懒加载 2026 版税则（8,972 条）。"""
    global _TARIFF
    if _TARIFF is None:
        p = DATA_DIR / "hs_codes_full.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        _TARIFF = {}
        for item in raw:
            code = str(item.get("hs_code", "")).replace(".", "")
            if len(code) == 8:
                _TARIFF[code] = item
    return _TARIFF


# ---------------------------------------------------------------- 沙箱

ALLOWED_MODULES = {"json", "math", "decimal", "datetime", "re", "itertools", "collections"}

BANNED_TOKENS = (
    "import os", "import sys", "import subprocess", "import shutil",
    "from os", "from sys", "from subprocess", "from shutil",
    "__import__", "open(", "eval(", "exec(", "compile(",
    "input(", "globals(", "locals(", "vars(", "getattr(", "setattr(",
    "socket", "urllib", "requests", "pathlib", "builtins",
)


def _check_code(code: str) -> str | None:
    """静态检查：命中禁用词返回原因，否则返回 None。"""
    lowered = code.lower()
    for tok in BANNED_TOKENS:
        if tok in lowered:
            return f"命中禁用词：{tok}"
    # import 白名单
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("import ") or s.startswith("from "):
            mod = s.split()[1].split(".")[0]
            if mod not in ALLOWED_MODULES:
                return f"不允许 import：{mod}"
    return None


def execute_python(code: str, timeout: int = 3) -> dict:
    """
    在沙箱里执行一段 Python，返回 stdout。

    返回 {ok, stdout, stderr, mode, elapsed_ms}
    mode: "subprocess" 表示真隔离；"exec" 表示降级
    """
    import time

    reason = _check_code(code)
    if reason:
        return {"ok": False, "stdout": "", "stderr": reason, "mode": "rejected", "elapsed_ms": 0}

    t0 = time.time()

    # 路径一：subprocess 真隔离
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            path = f.name
        r = subprocess.run(
            [sys.executable, "-I", "-S", path],
            capture_output=True, text=True, timeout=timeout,
        )
        Path(path).unlink(missing_ok=True)
        return {
            "ok": r.returncode == 0,
            "stdout": r.stdout[:4000],
            "stderr": r.stderr[:1000],
            "mode": "subprocess",
            "elapsed_ms": int((time.time() - t0) * 1000),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": f"超时（>{timeout}s）", "mode": "subprocess", "elapsed_ms": timeout * 1000}
    except Exception as exc:  # 环境不允许 subprocess，降级
        pass

    # 路径二：受限 exec（同进程，沙箱弱）
    import io
    from contextlib import redirect_stdout

    safe_builtins = {
        k: v for k, v in __builtins__.items()
        if k in {"print", "len", "sum", "min", "max", "abs", "round", "range",
                 "enumerate", "zip", "sorted", "list", "dict", "set", "tuple",
                 "str", "int", "float", "bool", "isinstance", "Exception"}
    } if isinstance(__builtins__, dict) else {
        k: getattr(__builtins__, k) for k in
        ("print", "len", "sum", "min", "max", "abs", "round", "range",
         "enumerate", "zip", "sorted", "list", "dict", "set", "tuple",
         "str", "int", "float", "bool", "isinstance", "Exception")
        if hasattr(__builtins__, k)
    }

    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(code, {"__builtins__": safe_builtins}, {})
        return {
            "ok": True, "stdout": buf.getvalue()[:4000], "stderr": "",
            "mode": "exec", "elapsed_ms": int((time.time() - t0) * 1000),
        }
    except Exception as exc:
        return {
            "ok": False, "stdout": buf.getvalue()[:2000], "stderr": f"{type(exc).__name__}: {exc}",
            "mode": "exec", "elapsed_ms": int((time.time() - t0) * 1000),
        }


# ---------------------------------------------------------------- 领域封装

def calc_duty(hs_code: str, quantity: float, unit_price: float,
              origin: str = "", preferential_rate: float | None = None) -> dict:
    """
    按税则算税。全部用 Decimal 算，避免浮点误差。

    hs_code: 8／10 位编码，可带点（如 "0101.2100"）
    quantity: 数量（按税则计量单位）
    unit_price: 单价（人民币）
    preferential_rate: 协定税率，给了就用它替代最惠国税率

    返回 {ok, hs_code, name, ...明细, total_tax, total_payable, note}
    """
    from decimal import Decimal, ROUND_HALF_UP

    code = str(hs_code).replace(".", "").strip()
    table = _load_tariff()

    item = table.get(code[:8])
    note = ""
    if item is None and len(code) >= 4:
        # 章级兜底：同章均值
        chapter = code[:2]
        same = [v for k, v in table.items() if k.startswith(chapter)]
        if same:
            avg = sum(float(x.get("import_tariff", 0)) for x in same) / len(same)
            item = {"hs_code": code, "name": f"第{chapter}章（章级估算）",
                    "import_tariff": avg, "vat_rate": 13, "consumption_tax": 0}
            note = f"未查到精确编码，按第{chapter}章 {len(same)} 条均值估算，仅供参考"


    if item is None:
        return {"ok": False, "error": f"税则表查不到 {hs_code}", "hs_code": code}

    if not item.get("consumption_tax"):
        note = (note + "；" if note else "") + "本数据源未收录消费税率，需消费税的品目请单独提供税率"

    d = lambda x: Decimal(str(x))
    qty = d(quantity)
    price = d(unit_price)
    cif = (qty * price).quantize(Decimal("0.01"), ROUND_HALF_UP)

    # 注意：数据源的 import_tariff 存的是百分数（10.0 表示 10%），必须 /100
    rate_pct = d(preferential_rate) if preferential_rate is not None else d(item.get("import_tariff", 0))
    rate = rate_pct / 100
    duty = (cif * rate).quantize(Decimal("0.01"), ROUND_HALF_UP)

    # 消费税是价内税：组成计税价格 = (CIF + 关税) / (1 - 消费税率)
    # 再乘以税率得税额。若直接 (CIF+关税)×税率，会把税额算小。
    ct_rate = d(item.get("consumption_tax", 0))
    if ct_rate and ct_rate > 0 and ct_rate < 100:
        r_ct = ct_rate / 100
        ct = ((cif + duty) / (Decimal("1") - r_ct) * r_ct).quantize(Decimal("0.01"), ROUND_HALF_UP)
    else:
        ct = Decimal("0.00")

    # 增值税基数 = CIF + 关税 + 消费税（消费税必须计入）
    vat_base = cif + duty + ct
    vat = (vat_base * d(item.get("vat_rate", 13)) / 100).quantize(Decimal("0.01"), ROUND_HALF_UP)

    total_tax = duty + vat + ct
    return {
        "ok": True,
        "hs_code": item.get("hs_code", code),
        "name": item.get("name", ""),
        "origin": origin,
        "quantity": str(qty), "unit_price": str(price), "cif": str(cif),
        "duty_rate": str(rate_pct) + "%", "duty": str(duty),
        "vat_rate": str(item.get("vat_rate", 13)), "vat": str(vat),
        "consumption_tax": str(ct),
        "total_tax": str(total_tax),
        "total_payable": str(cif + total_tax),
        "basis": item.get("basis", ""),
        "note": note,
    }


# ---------------------------------------------------------------- 工具 schema

TOOL_SCHEMAS = [
    {
        "name": "execute_python",
        "description": "在沙箱里执行一段 Python 并返回输出。用于精确计算、批量处理、格式转换——凡是模型心算不可靠的场合都走这里。禁用文件 IO、网络、子进程。",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "要执行的 Python 代码，用 print 输出结果"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "calc_duty",
        "description": "按 2026 版税则计算进口环节关税、增值税、消费税。金额用 Decimal 精确计算，不依赖模型推算。",
        "parameters": {
            "type": "object",
            "properties": {
                "hs_code": {"type": "string", "description": "8 位或 10 位 HS 编码，可带点"},
                "quantity": {"type": "number", "description": "数量，按税则计量单位"},
                "unit_price": {"type": "number", "description": "单价（人民币）"},
                "origin": {"type": "string", "description": "原产国，可选"},
                "preferential_rate": {"type": "number", "description": "协定税率（百分数，如 5 表示 5%），可选"},
            },
            "required": ["hs_code", "quantity", "unit_price"],
        },
    },
]
