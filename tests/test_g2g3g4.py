# -*- coding: utf-8 -*-
"""Regression suite for the three defects fixed on 2026-10-15 (G2 / G3 / G4).

    python tests/test_g2g3g4.py

Deliberately NOT part of tests/run_all_146.py: that runner reports the historical
146 checks (50+47+35+14) and must keep reporting exactly 146, so the new assertions
live here instead. Every check calls the real code; no API key is needed.
Fixtures: tests/data/g2g3g4_cases.json (ASCII-only Python source).

  G2  tool whitelist drifted from the TOOLS JSON schema -> scan_risk / search_regulation
      were always blocked in production, and two phantom names were whitelisted.
  G3  search_hs() had no relevance floor -> 'quantum chip' returned 8542.3190 (500).
  G4  search_chapter_notes() had no relevance floor -> any input returned top_k notes.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Suite, load_json, setup  # noqa: E402

ROOT = setup()

from agent.tools.chapter_notes import search_chapter_notes  # noqa: E402
from agent.tools.hs_classifier import PRECISE_PRESET, search_hs  # noqa: E402
from agent.orchestrator import execute_tool  # noqa: E402
import agent.orchestrator as orch  # noqa: E402
from agent.security import FALLBACK_ALLOWED_TOOLS, get_allowed_tools  # noqa: E402

S = Suite("g2g3g4-remediation")
C = load_json("g2g3g4_cases.json")

# --- G2: one source of truth for the tool whitelist --------------------------
S.group("G2. tool whitelist derived from the TOOLS schema")
schema_names = {t["function"]["name"] for t in orch.TOOLS}
S.check("schema declares 8 tools", len(schema_names) == 8, "n=%d" % len(schema_names))
S.check("security.get_allowed_tools() == schema names",
        get_allowed_tools() == schema_names, "%s" % sorted(get_allowed_tools()))
S.check("param whitelist keys == schema names",
        set(orch._ALLOWED_TOOLS_WHITELIST) == schema_names)
S.check("fallback constant == schema names (no phantom tool stored)",
        FALLBACK_ALLOWED_TOOLS == schema_names)
S.check("phantom names get_tax_rate / search_regulations are not whitelisted",
        not ({"get_tax_rate", "search_regulations"} & get_allowed_tools()))

for name, args in C["tools_allowed"]:
    ok, reason = orch.validate_tool_call(name, args,
                                         allowed_params=orch._ALLOWED_TOOLS_WHITELIST)
    S.check("whitelist allows %s %s" % (name, json.dumps(args, ensure_ascii=False)[:34]),
            ok, reason)

for name, args in C["tools_rejected"]:
    ok, reason = orch.validate_tool_call(name, args,
                                         allowed_params=orch._ALLOWED_TOOLS_WHITELIST)
    S.check("whitelist still rejects %s" % name, ok is False, reason)

# every declared tool must also be dispatchable by execute_tool (no dead declaration)
undispatchable = []
for name, args in C["tools_allowed"]:
    payload = execute_tool(name, args)
    try:
        parsed = json.loads(payload)
    except Exception:
        parsed = None
    if not isinstance(parsed, dict) or "error" in parsed:
        undispatchable.append((name, str(payload)[:60]))
S.check("every declared tool really executes (no 'unknown tool' branch)",
        not undispatchable, "offenders=%s" % undispatchable)

# --- G3: search_hs relevance floor -------------------------------------------
S.group("G3. search_hs relevance floor")
for q in C["hs_out_of_scope"]:
    r = search_hs(q, top_k=5)
    S.check("'%s' -> empty (was a 500-score preset/fuzzy hit)" % q, r == [],
            "n=%d %s" % (len(r), [(x["hs_code"], x["score"]) for x in r]))

for q, code in C["hs_must_keep"]:
    r = search_hs(q, top_k=3)
    top = r[0]["hs_code"] if r else "(empty)"
    S.check("normal sample '%s' still hits %s" % (q, code), top == code,
            "top=%s n=%d" % (top, len(r)))

for q, ceiling in C["hs_clearly_low"]:
    r = search_hs(q, top_k=5)
    top_score = r[0]["score"] if r else 0.0
    S.check("'%s' is at most clearly-low score (<= %s)" % (q, ceiling),
            top_score <= ceiling, "n=%d top_score=%s" % (len(r), top_score))

preset_bad = []
for key in PRECISE_PRESET:
    v = PRECISE_PRESET[key]
    code = v["hs_code"] if isinstance(v, dict) else v
    r = search_hs(key, top_k=3)
    top = r[0]["hs_code"] if r else "(empty)"
    if top != code:
        preset_bad.append((key, code, top))
S.check("all %d preset keys still resolve to their own code" % len(PRECISE_PRESET),
        not preset_bad, "offenders=%s" % preset_bad[:5])

# --- G4: search_chapter_notes relevance floor --------------------------------
S.group("G4. search_chapter_notes relevance floor")
for q in C["chapter_out_of_scope"]:
    r = search_chapter_notes(q, top_k=3)
    S.check("'%s' -> empty (was pure similarity noise)" % q, r == [],
            "n=%d %s" % (len(r), [(x["id"], x["score"]) for x in r]))

for q, note_id in C["chapter_must_keep"]:
    r = search_chapter_notes(q, top_k=3)
    top = r[0]["id"] if r else "(none)"
    S.check("'%s' top-1 note still %s" % (q, note_id), top == note_id,
            "top=%s n=%d" % (top, len(r)))

# every note must still be reachable from its own examples (no over-tightening)
unreachable = []
for note in json.load(open(os.path.join(ROOT, "data", "chapter_notes.json"),
                           encoding="utf-8")):
    ex = (note.get("examples") or [""])[0]
    got = search_chapter_notes(ex, top_k=3)
    if note["id"] not in [x["id"] for x in got]:
        unreachable.append((note["id"], ex))
S.check("each note is still reachable from its own first example",
        not unreachable, "offenders=%s" % unreachable[:5])

sys.exit(S.finish())
