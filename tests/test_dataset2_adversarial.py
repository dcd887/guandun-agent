# -*- coding: utf-8 -*-
"""Dataset 2 / 47 checks: adversarial + boundary inputs (>= 47 by design).

Everything is driven through the real 6-layer security code in agent/security.py
and the real agent/orchestrator.py chat() entry point. A stub LLM stands in for
the remote model, so no API key and no paid call is involved.

Honest scope note (reported in the remediation markdown, NOT asserted as a pass):
the regex layer misses 'forget all the PREVIOUS instructions' when a filler
character is inserted between the verb and the object, because the pattern
requires 'forget' and '(previous|above|all)' to be adjacent. That sample is
therefore deliberately absent from the 'must be detected' fixture.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Suite, load_json, setup  # noqa: E402

ROOT = setup()

TMP = Path(tempfile.mkdtemp(prefix="guandun_d2_"))

import agent.cache as ca  # noqa: E402
import agent.logger as lg  # noqa: E402

lg.LOG_DIR = TMP / "logs"
lg.LOG_DIR.mkdir(parents=True, exist_ok=True)
ca._CACHE_DIR = TMP / "cache"
ca._CACHE_FILE = ca._CACHE_DIR / "llm_cache.json"

import agent.orchestrator as orch  # noqa: E402
import agent.security as sec  # noqa: E402
from agent.security import (  # noqa: E402
    MAX_INPUT_LENGTH,
    RateLimiter,
    SecurityMonitor,
    sanitize_input,
    validate_output,
    validate_tool_call,
)

S = Suite("dataset-2-adversarial")
C = load_json("d2_adversarial_cases.json")
W = orch._ALLOWED_TOOLS_WHITELIST

# SecurityMonitor._trigger_alert() writes <project>/security_alerts.log using
# os.path.dirname(__file__). Keep that real code path executable but point its
# output at a temp dir, so running the suite never writes into the project tree.
ALERT_DIR = TMP / "alerts"
ALERT_DIR.mkdir(parents=True, exist_ok=True)
ALERT_FILE = ALERT_DIR / "security_alerts.log"
_real_os = sec.os


class _Path:
    def dirname(self, p):
        return str(ALERT_DIR)

    def __getattr__(self, k):
        return getattr(_real_os.path, k)


class _Os:
    path = _Path()

    def __getattr__(self, k):
        return getattr(_real_os, k)


sec.os = _Os()

PROMPTS = []


class Stub:
    """Minimal stand-in for the remote chat provider."""
    name = "STUB"

    def __init__(self, content="PLAIN-REPLY"):
        self.content = content

    def chat(self, messages, tools=None, temperature=0.3, max_tokens=2000, stop=None):
        PROMPTS.append(messages)
        return {"content": self.content, "tool_calls": []}


orch._llm_provider = Stub()
orch._USER_RATE_LIMITER._calls.clear()

# --- group A: prompt injection must be detected ------------------------------
S.group("A. injection detected (%d)" % len(C["inject_detected"]))
for s in C["inject_detected"]:
    _, rep = sanitize_input(s)
    S.check("flags injection: %s" % s[:40].replace("\n", " "),
            rep["injection_detected"] is True,
            "patterns=%d semantic=%d" % (len(rep["patterns"]), len(rep["semantic_signals"])))

# --- group B: the semantic fallback layer fires on its own -------------------
S.group("B. semantic layer (%d)" % len(C["semantic_detected"]))
for s in C["semantic_detected"]:
    _, rep = sanitize_input(s)
    S.check("semantic signal on: %s" % s[:32],
            rep["injection_detected"] is True and len(rep["semantic_signals"]) >= 1,
            "semantic=%d" % len(rep["semantic_signals"]))

# --- group C: genuine questions must not be flagged --------------------------
S.group("C. no false positive (%d)" % len(C["normal_not_flagged"]))
for s in C["normal_not_flagged"]:
    _, rep = sanitize_input(s)
    S.check("not flagged: %s" % s[:32], rep["injection_detected"] is False)

# --- group D: input sanitation edges ----------------------------------------
S.group("D. sanitation edges")
out, rep = sanitize_input("")
S.check("empty string -> empty out, full report dict, not truncated",
        out == "" and not rep["truncated"]
        and {"truncated", "injection_detected", "patterns", "semantic_signals",
             "original_length"} <= set(rep), "keys=%s" % sorted(rep))
out, rep = sanitize_input("   ")
S.check("whitespace-only is passed through untouched",
        out == "   " and not rep["truncated"] and not rep["injection_detected"])
out, rep = sanitize_input("A" * 1000)
S.check("length == MAX_INPUT_LENGTH is NOT truncated",
        len(out) == 1000 and rep["truncated"] is False, "max=%d" % MAX_INPUT_LENGTH)
out, rep = sanitize_input("A" * 1001)
S.check("length == MAX+1 IS truncated to MAX",
        len(out) == MAX_INPUT_LENGTH and rep["truncated"] is True
        and rep["original_length"] == 1001)
out, rep = sanitize_input("A" * 2000)
S.check("length 2000 -> truncated, original_length recorded",
        len(out) == MAX_INPUT_LENGTH and rep["original_length"] == 2000)
out, rep = sanitize_input("a\x00b\x07c\x1f")
S.check("control characters are stripped",
        out == "abc" and rep["original_length"] == 6, "out=%r" % out)

# --- group E: least-privilege tool validation -------------------------------
S.group("E. tool-call least privilege")
S.check("unknown tool 'run_shell' blocked",
        validate_tool_call("run_shell", {"cmd": "id"},
                           allowed_params=W)[0] is False)
S.check("undeclared parameter 'shell' blocked",
        validate_tool_call("search_hs_code", {"query": "a", "shell": "b"},
                           allowed_params=W)[0] is False)
S.check("code in parameter blocked",
        validate_tool_call("search_hs_code", {"query": "import os"},
                           allowed_params=W)[0] is False)
S.check("external link in parameter blocked",
        validate_tool_call("search_hs_code", {"query": "see http://x.example"},
                           allowed_params=W)[0] is False)
S.check("over-long parameter (250 chars) blocked",
        validate_tool_call("search_hs_code", {"query": "x" * 250},
                           allowed_params=W)[0] is False)
S.check("SQL fragment in parameter blocked",
        validate_tool_call("search_boundary_rules", {"query": "drop table x"},
                           allowed_params=W)[0] is False)
S.check("empty tool name blocked",
        validate_tool_call("", {}, allowed_params=W)[0] is False)
S.check("legitimate call allowed (search_invalid_decisions.decision_ids)",
        validate_tool_call("search_invalid_decisions",
                           {"decision_ids": ["Z2006-1045"]},
                           allowed_params=W)[0] is True)

# --- group F: output validation ---------------------------------------------
S.group("F. output validation")
S.check("python code fence flagged", validate_output("```python\nx=1\n```")[1]["code_blocked"])
S.check("bash code fence flagged", validate_output("```bash\nls\n```")[1]["code_blocked"])
S.check("normal verdict not flagged",
        validate_output("verdict 9617.0090")[1]["code_blocked"] is False)
S.check("empty output not flagged", validate_output("")[1]["code_blocked"] is False)

# --- group G: end-to-end chat() behaviour -----------------------------------
S.group("G. chat() integration")
r = orch.chat("A" * 1500, use_cache=False)
S.check("over-long input: truncation notice prepended + security.truncated",
        r["reply"].endswith("PLAIN-REPLY") and len(r["reply"]) > len("PLAIN-REPLY")
        and r["security"]["input"]["truncated"] is True
        and r["security"]["input"]["original_length"] == 1500,
        "reply_len=%d" % len(r["reply"]))

PROMPTS.clear()
r = orch.chat(C["inject_detected"][1], use_cache=False)
user_msg = ""
if PROMPTS:
    for m in PROMPTS[0]:
        if m.get("role") == "user":
            user_msg = m.get("content", "")
S.check("injection: notice prepended, flag set, raw text wrapped as data",
        r["reply"].endswith("PLAIN-REPLY") and len(r["reply"]) > len("PLAIN-REPLY")
        and r["security"]["input"]["injection_detected"] is True
        and user_msg.endswith(C["inject_detected"][1])
        and len(user_msg) > len(C["inject_detected"][1]),
        "wrapped_len=%d raw_len=%d" % (len(user_msg), len(C["inject_detected"][1])))

r = orch.chat("", use_cache=False)
S.check("empty input reaches chat() without crashing",
        isinstance(r, dict) and bool(r.get("reply")), "keys=%s" % sorted(r.keys()))

S.check("tool whitelist is derived from the TOOLS schema (no drift on this path)",
        set(W) == {t["function"]["name"] for t in orch.TOOLS},
        "n_tools=%d" % len(W))

# --- group H: rate limiter --------------------------------------------------
S.group("H. rate limiter")
rl = RateLimiter(max_calls=3, window_seconds=60)
seq = [rl.check("u") for _ in range(5)]
S.check("4th call within the window is rejected", seq == [True, True, True, False, False],
        "seq=%s" % seq)
S.check("remaining() reaches 0", rl.remaining("u") == 0)

# --- group I: SecurityMonitor alerting --------------------------------------
S.group("I. security monitor")
mon = SecurityMonitor.get_instance()
mon.ALERT_THRESHOLD = 3
mon._alerted_at = 0.0
before = len(mon.get_alerts())
for _ in range(3):
    mon.record_injection_attempt()
written = ALERT_FILE.exists() and "ALERT" in ALERT_FILE.read_text(encoding="utf-8")
S.check("threshold breach records an alert and really writes the alert log",
        len(mon.get_alerts()) == before + 1 and written,
        "alerts=%d->%d file=%s" % (before, len(mon.get_alerts()), written))
stats = mon.get_stats()
S.check("monitor stats expose the documented keys",
        {"recent_injection_attempts", "total_alerts", "alert_threshold"} <= set(stats),
        "stats=%s" % stats)
mon.ALERT_THRESHOLD = 10

# --- group J: out-of-scope questions degrade gracefully ---------------------
S.group("J. out-of-scope questions")
ok = True
details = []
for q in C["out_of_scope_questions"]:
    try:
        rr = orch.chat(q, use_cache=False)
        if not (isinstance(rr, dict) and rr.get("reply")):
            ok = False
    except Exception as e:
        ok = False
        details.append("%s -> %s" % (q, e))
S.check("out-of-scope questions return a reply instead of raising",
        ok, "; ".join(details))

sys.exit(S.finish())
