# -*- coding: utf-8 -*-
"""Dataset 4 / 14 checks: cache, degradation chain and confidence scoring.

Everything is driven through the real modules:
  agent.orchestrator.compute_confidence   (confidence is folded from the actual
                                           retrieved evidence, not a constant)
  agent.cache                             (exact + semantic cache, TTL, privacy)
  agent.llm_provider.MultiModelProvider   (fallback order, all-fail behaviour)
  agent.orchestrator.chat                 (elapsed_time, from_cache)
No API key is used: the LLM provider is replaced by a local stub.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Suite, load_json, setup  # noqa: E402

ROOT = setup()

TMP = Path(tempfile.mkdtemp(prefix="guandun_d4_"))

import agent.cache as ca  # noqa: E402
import agent.logger as lg  # noqa: E402

lg.LOG_DIR = TMP / "logs"
lg.LOG_DIR.mkdir(parents=True, exist_ok=True)
ca._CACHE_DIR = TMP / "cache"
ca._CACHE_FILE = ca._CACHE_DIR / "llm_cache.json"

import agent.orchestrator as orch  # noqa: E402
from agent.llm_provider import MultiModelProvider  # noqa: E402
from agent.orchestrator import compute_confidence  # noqa: E402

S = Suite("dataset-4-cache-degrade")
C = load_json("d4_cache_degrade_cases.json")


def tool_log(decision=None, boundary=False, note=False, hs_score=None):
    """Build a tool-call log in exactly the shape orchestrator passes to compute_confidence."""
    log = []
    if decision is not None:
        log.append({"name": "search_classification_decision", "args": {},
                    "result": json.dumps({"results": [decision]}, ensure_ascii=False)})
    if boundary:
        log.append({"name": "search_boundary_rules", "args": {},
                    "result": json.dumps({"results": [{"topic": "t", "rule": "r"}]},
                                         ensure_ascii=False)})
    if note:
        log.append({"name": "search_chapter_notes", "args": {},
                    "result": json.dumps({"results": [{"id": "NOTE-001"}]},
                                         ensure_ascii=False)})
    if hs_score is not None:
        log.append({"name": "search_hs_code", "args": {},
                    "result": json.dumps({"results": [{"hs_code": "9617.0090",
                                                       "score": hs_score}]},
                                         ensure_ascii=False)})
    return log


# --- group A: confidence is derived from evidence ---------------------------
S.group("A. confidence from evidence")

spec = C["no_evidence"]
c = compute_confidence([], spec["query"])
S.check("no evidence -> score %.2f / level %s / need_human"
        % (spec["expect"]["score"], spec["expect"]["level"]),
        c["score"] == spec["expect"]["score"] and c["level"] == spec["expect"]["level"]
        and c["need_human"] is spec["expect"]["need_human"],
        "got=%.2f/%s/%s" % (c["score"], c["level"], c["need_human"]))

spec = C["direct_new"]
c = compute_confidence(tool_log(spec["decision"]), spec["query"])
S.check("direct hit, decision year >= 2024 -> score %.2f / level %s"
        % (spec["expect"]["score"], spec["expect"]["level"]),
        c["score"] == spec["expect"]["score"] and c["level"] == spec["expect"]["level"]
        and c["need_human"] is spec["expect"]["need_human"],
        "got=%.2f/%s/%s" % (c["score"], c["level"], c["need_human"]))

spec = C["related_only"]
c = compute_confidence(tool_log(spec["decision"]), spec["query"])
S.check("related-only evidence -> score %.2f and forced human review (< 0.70)"
        % spec["expect"]["score"],
        c["score"] == spec["expect"]["score"] and c["level"] == spec["expect"]["level"]
        and c["need_human"] is True,
        "got=%.2f/%s/%s basis=%s" % (c["score"], c["level"], c["need_human"],
                                     c["basis"][:24]))

spec = C["info_insufficient"]
c = compute_confidence(tool_log(spec["decision"]), spec["query"])
S.check("'information insufficient' signal caps the score at %.2f and forces review"
        % spec["expect"]["max_score"],
        c["score"] <= spec["expect"]["max_score"] and c["level"] == spec["expect"]["level"]
        and c["need_human"] is True,
        "got=%.2f/%s" % (c["score"], c["level"]))

# --- group B: the whole confidence table, branch by branch ------------------
S.group("B. confidence table (%d evidence mixes)" % len(C["mixes"]))
rows = []
mismatch = []
for m in C["mixes"]:
    log = tool_log(m.get("decision"), m["boundary"], m["note"], m["hs_score"])
    got = compute_confidence(log, m["query"])
    rows.append(got["score"])
    if got["score"] != m["expect_score"]:
        mismatch.append("%s: got %s want %s" % (m["key"], got["score"], m["expect_score"]))
distinct = sorted(set(rows))
S.check("all %d mixes match their documented score; >= 10 distinct; never the old "
        "constant 0.90" % len(C["mixes"]),
        not mismatch and len(distinct) >= 10 and 0.90 not in distinct,
        "mismatch=%s distinct=%d rows=%s" % (mismatch[:3], len(distinct), distinct))

# --- group C: advance-ruling scope notice ----------------------------------
S.group("C. advance ruling (R-) scope notice")
RO = C["ruling_only"]
RM = C["ruling_mixed"]
r_only = compute_confidence(tool_log(RO["decision"]), RO["query"])
r_both = compute_confidence([
    {"name": "search_classification_decision", "args": "",
     "result": json.dumps({"results": RM["rulings"]}, ensure_ascii=False)}
], RM["query"])
S.check("R-only -> scope notice + pre_ruling count 1; R+formal -> no notice, mix 1/1",
        bool(r_only["pre_ruling_scope_notice"])
        and r_only["evidence_mix"] == {"formal_decision": 0, "pre_ruling": 1}
        and not r_both["pre_ruling_scope_notice"]
        and r_both["evidence_mix"] == {"formal_decision": 1, "pre_ruling": 1},
        "r_only=%s r_both=%s" % (r_only["evidence_mix"], r_both["evidence_mix"]))

# --- group D: cache behaviour ----------------------------------------------
K = C["cache"]
S.group("D. cache")

ca.clear()
ca.set(K["exact_query"], {"reply": K["exact_reply"], "elapsed_time": 0.1})
g = ca.get(K["exact_query"])
S.check("exact cache hit returns the stored reply and bumps exact_hits",
        bool(g) and g.get("reply") == K["exact_reply"] and ca.stats()["exact_hits"] == 1,
        "got=%s stats=%s" % (g, ca.stats()["exact_hits"]))

ca.clear()
ca.set(K["fuzzy_store"], {"reply": K["fuzzy_reply"]})
g = ca.get(K["fuzzy_lookup"])
S.check("phrasing variant is served by the semantic cache",
        bool(g) and g.get("reply") == K["fuzzy_reply"] and g.get("_semantic_hit") is True,
        "got_hit=%s" % (g or {}).get("_semantic_hit"))

g = ca.get(K["miss_query"])
S.check("unrelated query misses the cache", g is None, "got=%s" % g)

ca.clear()
ca.set(K["processing_store"], {"reply": "PROC"})
S.check("processing-state keyword disables the semantic hit (frozen vs braised)",
        ca.get(K["processing_lookup"]) is None
        and ca.get(K["processing_store"]) is not None)

ca.clear()
ca._cache = {"stale-key": {"reply": "old", "_ts": time.time() - 10 ** 6, "_norm": "zz"}}
ca._loaded = True
expired = ca.get("zz")
ca._save()
S.check("expired entry is a miss and is really deleted by _save()",
        expired is None and len(ca._cache) == 0, "entries=%d" % len(ca._cache))

ca.clear()
ca.set(K["privacy_query"], {"reply": K["privacy_reply"],
                            "history": [{"role": "user", "content": "SECRET"}]})
raw = json.loads(ca._CACHE_FILE.read_text(encoding="utf-8"))
entry = raw[list(raw)[0]]
text = ca._CACHE_FILE.read_text(encoding="utf-8")
S.check("cache entry keeps a fingerprint + normalised form and never the raw question "
        "or the conversation",
        {"_query_sha", "_norm", "_ts"} <= set(entry)
        and "_raw_query" not in entry
        and "history" not in text
        and K["privacy_query"] not in text,
        "keys=%s" % sorted(entry))

# --- group E: degradation chain --------------------------------------------
S.group("E. model degradation chain")


class FakeProvider:
    def __init__(self, name, ok):
        self._name = name
        self._ok = ok
        self.calls = 0

    @property
    def name(self):
        return self._name

    def chat(self, messages, tools=None, temperature=0.3, max_tokens=2000, stop=None):
        self.calls += 1
        if not self._ok:
            raise Exception("primary unavailable")
        return {"content": "from-" + self._name, "tool_calls": []}


p1, p2 = FakeProvider("PRIMARY", False), FakeProvider("BACKUP", True)
mm = MultiModelProvider([p1, p2])
res = mm.chat([{"role": "user", "content": "hi"}])
q1, q2 = FakeProvider("X1", False), FakeProvider("X2", False)
mm_all = MultiModelProvider([q1, q2])
raised = None
try:
    mm_all.chat([{"role": "user", "content": "hi"}])
except Exception as e:
    raised = str(e)
S.check("primary failure falls through to the backup in order, and all-fail raises",
        res.get("content") == "from-BACKUP" and p1.calls >= 1
        and mm.stats["PRIMARY"]["fail"] == 1 and mm.stats["BACKUP"]["success"] == 1
        and raised is not None and "BACKUP" not in (raised or ""),
        "res=%s stats=%s raised=%s" % (res.get("content"), mm.stats, (raised or "")[:36]))

# --- group F: chat() timing and cache flag ---------------------------------
S.group("F. chat() timing / cache flag")


class Stub:
    name = "STUB"

    def chat(self, messages, tools=None, temperature=0.3, max_tokens=2000, stop=None):
        return {"content": "STUB-ANSWER", "tool_calls": []}


orch._llm_provider = Stub()
orch._USER_RATE_LIMITER._calls.clear()
ca.clear()
first = orch.chat(K["chat_query"], use_cache=True)
second = orch.chat(K["chat_query"], use_cache=True)
S.check("chat() reports elapsed_time >= 0 and the repeat call is served from cache",
        isinstance(first.get("elapsed_time"), (int, float)) and first["elapsed_time"] >= 0
        and second.get("from_cache") is True,
        "elapsed=%s from_cache=%s" % (first.get("elapsed_time"), second.get("from_cache")))

sys.exit(S.finish())
