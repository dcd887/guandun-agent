# -*- coding: utf-8 -*-
"""Dataset 1 / 50 checks: basic HS-code retrieval regression (>= 50 by design).

Scope: the retrieval BEHAVIOUR of the shipped main library
(data/classification_decisions.json = 1956 records; data/hs_codes_full.json).
Every check calls the real functions:
  agent.tools.hs_classifier.search_classification_decisions
  agent.tools.hs_classifier.search_hs
  agent.tools.hs_classifier.get_hs_detail
  agent.orchestrator.execute_tool
No API key is needed; all retrieval is local.

Known history (reported in the remediation markdown, no longer a limitation as of
2026-10-15): search_hs() used to have no relevance floor, so an out-of-scope term such
as 'quantum chip' returned a code with score 500 via the precise-preset path. The floor
for search_hs() now exists in agent/tools/hs_classifier.py (structural gate
_preset_match_ok / _is_name_level_hs_match + score gate MIN_HS_MATCH_SCORE=30 /
MIN_HS_MATCH_SCORE_STRICT=60). This suite is unchanged on purpose (still 50 checks);
the new behaviour is asserted in tests/test_g2g3g4.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Suite, grams, load_json, setup  # noqa: E402

ROOT = setup()

from agent.tools.hs_classifier import (  # noqa: E402
    get_hs_detail,
    search_classification_decisions,
    search_hs,
)
from agent.orchestrator import execute_tool  # noqa: E402

S = Suite("dataset-1-hs-retrieval")
C = load_json("d1_retrieval_cases.json")


def dec(q):
    return search_classification_decisions(q)


# --- group A: top-1 ranking correctness -------------------------------------
S.group("A. top-1 hit (%d)" % len(C["top1"]))
for q, token in C["top1"]:
    r = dec(q)
    top = r[0]["name"] if r else "(empty)"
    S.check("top1 of '%s' contains '%s'" % (q, token),
            bool(r) and token in top, "n=%d top=%s" % (len(r), top[:24]))

# --- group B: the expected decision is present in the result set ------------
S.group("B. expected decision_id present (%d)" % len(C["contains_id"]))
for q, did in C["contains_id"]:
    r = dec(q)
    ids = [x["decision_id"] for x in r]
    S.check("'%s' returns %s" % (q, did), did in ids, "ids=%s" % ids)

# --- group C: out-of-scope queries must return no precedent -----------------
S.group("C. out-of-scope -> empty result set (%d)" % len(C["out_of_scope"]))
for q in C["out_of_scope"]:
    r = dec(q)
    S.check("'%s' -> no precedent" % q, r == [],
            "n=%d %s" % (len(r), [x["name"][:14] for x in r]))

# --- group D: coverage holes must also return empty (design intent) ---------
S.group("D. no direct precedent -> empty (%d)" % len(C["coverage_hole"]))
for q in C["coverage_hole"]:
    r = dec(q)
    S.check("'%s' -> empty (no direct precedent)" % q, r == [],
            "n=%d %s" % (len(r), [x["name"][:14] for x in r]))

# --- group E: result set is capped -----------------------------------------
S.group("E. result cap (%d)" % len(C["cap"]))
for q in C["cap"]:
    r = dec(q)
    S.check("'%s' returns 1..5 rows" % q, 1 <= len(r) <= 5, "n=%d" % len(r))

# --- group F: record shape --------------------------------------------------
S.group("F. record shape (%d)" % len(C["shape"]))
for q in C["shape"]:
    r = dec(q)
    ok = bool(r)
    keys = set()
    if ok:
        keys = set(r[0].keys())
        ok = {"decision_id", "hs_code", "name", "year", "description", "basis"} <= keys
    S.check("'%s' row has the documented keys" % q, ok, "keys=%s" % sorted(keys))

# --- group G: no unrelated rows (2-gram overlap floor) ----------------------
S.group("G. unrelated-result floor")
total = 0
unrelated = []
for q in C["ngram_floor"]:
    for x in dec(q):
        total += 1
        if not (grams(q) & grams(x["name"])):
            unrelated.append((q, x["name"]))
S.check("every returned row shares a 2-gram with the query",
        total > 0 and not unrelated,
        "rows=%d unrelated=%d %s" % (total, len(unrelated), unrelated[:2]))

# --- group H: plain HS code text search ------------------------------------
S.group("H. search_hs exact code (%d)" % len(C["hs_exact"]))
for q, code in C["hs_exact"]:
    r = search_hs(q, top_k=3)
    top = r[0]["hs_code"] if r else "(empty)"
    S.check("search_hs('%s') top1 == %s" % (q, code), top == code, "top=%s" % top)

# --- group I: code detail lookup -------------------------------------------
S.group("I. get_hs_detail")
d = get_hs_detail("9617.0090")
S.check("known code 9617.0090 returns a detail dict with name+import_tax_rate",
        isinstance(d, dict) and "name" in d and "import_tax_rate" in d)
S.check("unknown code 9999.9999 returns None", get_hs_detail("9999.9999") is None)

# --- group J: tool layer reports the empty result honestly ------------------
S.group("J. execute_tool empty-result note")
payload = None
try:
    import json as _json
    payload = _json.loads(execute_tool("search_classification_decision",
                                       {"query": C["out_of_scope"][0]}))
except Exception as e:
    payload = {"error": str(e)}
S.check("execute_tool(search_classification_decision) returns empty + _note",
        isinstance(payload, dict) and payload.get("results") == [] and payload.get("_note"),
        "keys=%s" % sorted(payload.keys()) if isinstance(payload, dict) else payload)

sys.exit(S.finish())
