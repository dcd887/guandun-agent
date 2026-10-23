# -*- coding: utf-8 -*-
"""Dataset 3 / 35 checks: audit + rule-engine cases (>= 35 by design).

Covers, by really calling the code:
  * data/boundary_rules.json (26 rules) via agent.tools.boundary_rules
  * data/chapter_notes.json (22 notes) via agent.tools.chapter_notes
  * the legal-effect wording split between formal classification decisions
    (J/Z/W -> customs announcement number) and advance rulings (R- -> ruling
    document number), read from the real data and asserted through
    agent.tools.hs_classifier.search_classification_decisions
  * data/invalid_decisions.json (7 withdrawn/lapsed decisions) and the
    agent.orchestrator.ensure_invalid_decision_mentioned guard

Known history (reported in the remediation markdown, no longer a limitation as of
2026-10-15): search_chapter_notes() used to have no relevance floor - any input returned
top_k notes, because the SequenceMatcher similarity term was always > 0. It now requires
example-level evidence plus MIN_NOTE_MATCH_SCORE (see agent/tools/chapter_notes.py).
This suite is unchanged on purpose (still 35 checks); the new behaviour is asserted in
tests/test_g2g3g4.py.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Suite, load_data_json, load_json, setup  # noqa: E402

ROOT = setup()

from agent.tools.boundary_rules import BOUNDARY_RULES, search_boundary_rules  # noqa: E402
from agent.tools.chapter_notes import search_chapter_notes  # noqa: E402
from agent.tools.hs_classifier import search_classification_decisions  # noqa: E402
from agent.orchestrator import ensure_invalid_decision_mentioned  # noqa: E402

S = Suite("dataset-3-audit-rules")
C = load_json("d3_audit_cases.json")

# --- group A: boundary rule set integrity -----------------------------------
S.group("A. boundary rule set integrity")
S.check("boundary rule count == %d" % C["expected_boundary_count"],
        len(BOUNDARY_RULES) == C["expected_boundary_count"],
        "n=%d" % len(BOUNDARY_RULES))

bad = []
for i, r in enumerate(BOUNDARY_RULES):
    if not (r.get("topic") and r.get("rule") and r.get("keywords")
            and r.get("correct_examples")):
        bad.append(i)
    if not all(set(C["example_keys"]) <= set(ex) for ex in r.get("correct_examples", [])):
        bad.append(("ex", i))
S.check("every rule carries topic/rule/keywords and 3-field examples",
        not bad, "offenders=%s" % bad[:4])

thin = [i for i, r in enumerate(BOUNDARY_RULES) if len(r.get("keywords", [])) < 3]
S.check("every rule has >= 3 keywords", not thin, "offenders=%s" % thin)

# --- group B: every rule is reachable by its own first keyword --------------
S.group("B. reachability")
unreachable = []
for i, r in enumerate(BOUNDARY_RULES):
    kws = r.get("keywords", [])
    if not kws or not search_boundary_rules(kws[0]):
        unreachable.append(i)
S.check("all %d rules return >= 1 hit for their own first keyword"
        % len(BOUNDARY_RULES), not unreachable, "unreachable=%s" % unreachable)

# --- group C: rule self-ranking --------------------------------------------
S.group("C. self-ranking in top-3 (%d rules)" % len(C["boundary_selfhit_idx"]))
for i in C["boundary_selfhit_idx"]:
    r = BOUNDARY_RULES[i]
    hits = search_boundary_rules(r["keywords"][0])
    topics = [h["topic"] for h in hits]
    S.check("rule[%d] ranks itself in top-3" % i,
            r["topic"] in topics,
            "kw=%s got=%s" % (r["keywords"][0][:12], [t[:16] for t in topics]))

# --- group D: boundary rule false-positive control --------------------------
S.group("D. no boundary-rule false positive")
for q in C["boundary_negative"]:
    hits = search_boundary_rules(q)
    S.check("'%s' matches no boundary rule" % q, hits == [],
            "n=%d %s" % (len(hits), [h["topic"][:16] for h in hits]))

# --- group E: chapter note set integrity ------------------------------------
S.group("E. chapter note set integrity")
notes = load_data_json("chapter_notes.json")
S.check("chapter note count == %d" % C["expected_chapter_note_count"],
        len(notes) == C["expected_chapter_note_count"], "n=%d" % len(notes))
missing = [n.get("id") for n in notes
           if not all(n.get(k) for k in ("id", "chapter", "type", "rule", "correct_code",
                                         "wrong_code", "examples", "basis"))]
S.check("every note carries the full documented field set", not missing,
        "offenders=%s" % missing[:4])

# --- group F: chapter note retrieval precision ------------------------------
S.group("F. chapter note retrieval (%d)" % len(C["chapter_top1"]))
for q, note_id in C["chapter_top1"]:
    got = search_chapter_notes(q, top_k=3)
    top = got[0]["id"] if got else "(none)"
    S.check("'%s' top-1 note == %s" % (q, note_id), top == note_id,
            "top=%s score=%s" % (top, got[0]["score"] if got else None))

# --- group G: citation formatting (announcement vs ruling number) ----------
S.group("G. citation / legal-effect wording")
with open(os.path.join(ROOT, "data", "classification_decisions.json"),
          encoding="utf-8") as f:
    decisions = json.load(f)["decisions"]
formal = [d for d in decisions if str(d.get("decision_id", ""))[:1] in ("J", "Z", "W")]
pre = [d for d in decisions if str(d.get("decision_id", ""))[:1] == "R"]

no_ann = [d.get("decision_id") for d in formal if not (d.get("announcement") or "").strip()]
S.check("every formal decision (J/Z/W) cites a document number",
        not no_ann, "n_formal=%d missing=%s" % (len(formal), no_ann[:3]))

bad_ann = [d.get("decision_id") for d in formal
           if not all(m in (d.get("announcement") or "")
                      for m in C["formal_announcement_markers"])]
S.check("every formal announcement carries the announcement markers",
        not bad_ann, "markers=%s offenders=%s" % (C["formal_announcement_markers"],
                                                  bad_ann[:3]))

bad_pre = [d.get("decision_id") for d in pre
           if not (d.get("announcement") or "").startswith(C["pre_announcement_prefix"])]
S.check("every advance ruling cites a ruling document (not an announcement)",
        not bad_pre, "n_pre=%d offenders=%s" % (len(pre), bad_pre[:3]))

mismatch = [d.get("decision_id") for d in pre
            if d.get("decision_id") not in (d.get("announcement") or "")]
S.check("ruling citation number equals the ruling decision_id",
        not mismatch, "offenders=%s" % mismatch[:3])

S.check("prefix counts match the knowledge-base report (%d formal / %d pre)"
        % (C["expected_formal_count"], C["expected_pre_count"]),
        len(formal) == C["expected_formal_count"]
        and len(pre) == C["expected_pre_count"],
        "formal=%d pre=%d" % (len(formal), len(pre)))
S.check("decision_id prefixes are exactly J/Z/W (formal) and R (advance ruling)",
        {str(d.get("decision_id", ""))[:1] for d in decisions} == {"J", "Z", "W", "R"},
        "prefixes=%s" % sorted({str(d.get("decision_id", ""))[:1] for d in decisions}))

hit = search_classification_decisions(C["formal_hit_query"])
S.check("a formal hit still exposes its announcement to the caller",
        bool(hit) and bool((hit[0].get("announcement") or "").strip()),
        "n=%d ann=%s" % (len(hit), (hit[0].get("announcement") if hit else None)))
S.check("formal hit decision_id matches [JZW]YYYY-NNN",
        bool(hit) and re.match(r"^[JZW]\d{4}-\d+$", hit[0]["decision_id"]) is not None,
        "id=%s" % (hit[0]["decision_id"] if hit else None))

phit = search_classification_decisions(C["pre_hit_query"])
S.check("advance-ruling hit decision_id carries the R- prefix",
        bool(phit) and re.match(r"^R-", phit[0]["decision_id"]) is not None,
        "id=%s" % (phit[0]["decision_id"] if phit else None))

# --- group H: withdrawn / lapsed decisions ----------------------------------
S.group("H. withdrawn and lapsed decisions")
inv = load_data_json("invalid_decisions.json").get("decisions", [])
S.check("invalid-decision ledger holds %d entries with a known action"
        % C["expected_invalid_count"],
        len(inv) == C["expected_invalid_count"]
        and all(d.get("action") in C["invalid_actions"] for d in inv),
        "n=%d actions=%s" % (len(inv), sorted({d.get("action") for d in inv})))

entry = inv[0]
# chat() hands this guard {"id", "action", "note"} records (see orchestrator.chat),
# so normalise the ledger row into that contract before calling it.
detected = {"id": entry["decision_id"], "action": entry["action"],
            "note": entry.get("note", "")}
plain = "The conclusion is 9617.0090."
guarded = ensure_invalid_decision_mentioned(plain, [detected])
again = ensure_invalid_decision_mentioned(guarded, [detected])
S.check("guard prepends a warning naming the decision, and is idempotent",
        C["warning_marker"] in guarded and entry["decision_id"] in guarded
        and guarded != plain and again == guarded,
        "delta=%d idem=%s" % (len(guarded) - len(plain), again == guarded))

sys.exit(S.finish())
