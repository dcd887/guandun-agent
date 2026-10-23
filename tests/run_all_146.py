# -*- coding: utf-8 -*-
"""Runner for the four-dataset regression suite (50 + 47 + 35 + 14 = 146 checks).

    python tests/run_all_146.py

Runs each dataset suite as its own process (so module-level state cannot leak
between datasets), prints the per-dataset check count and the grand total, and
also runs the two older suites (tests/test_relevance.py, tests/test_security.py)
as a separate "legacy" group so the historical 61 checks stay visible.

Exit code 0 only when every suite reports 0 failures.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

DATASETS = [
    ("dataset-1 (HS retrieval)", "test_dataset1_hs_retrieval.py", 50),
    ("dataset-2 (adversarial)", "test_dataset2_adversarial.py", 47),
    ("dataset-3 (audit/rules)", "test_dataset3_audit_rules.py", 35),
    ("dataset-4 (cache/degrade)", "test_dataset4_cache_degrade.py", 14),
]

LEGACY = [
    ("legacy: relevance", "test_relevance.py", None),
    ("legacy: security", "test_security.py", None),
]

SUMMARY_RE = re.compile(r"checks=(\d+) PASS (\d+) / FAIL (\d+)")


def run(path):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    p = subprocess.run([sys.executable, os.path.join(HERE, path)],
                       cwd=os.path.dirname(HERE), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", errors="replace")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    failed = []
    rows = []

    for label, path, expected in DATASETS:
        print("#" * 72)
        print("# %s   (%s)" % (label, path))
        print("#" * 72)
        rc, out = run(path)
        print(out)
        m = None
        for line in out.splitlines():
            mm = SUMMARY_RE.search(line)
            if mm:
                m = (int(mm.group(1)), int(mm.group(2)), int(mm.group(3)))
        if m is None:
            rows.append((label, -1, -1, -1, "no summary line"))
            failed.append(label)
            continue
        checks, passed, nfail = m
        note = "" if (expected is None or checks == expected) else "EXPECTED %d" % expected
        rows.append((label, checks, passed, nfail, note))
        if rc != 0 or nfail:
            failed.append(label)

    print("#" * 72)
    print("# legacy suites (kept, not part of the 146)")
    print("#" * 72)
    for label, path, _ in LEGACY:
        rc, out = run(path)
        tail = [l for l in out.splitlines() if l.startswith("PASS ")]
        print("%-26s rc=%d  %s" % (label, rc, tail[-1] if tail else "no summary"))
        if rc != 0:
            failed.append(label)

    print("")
    print("=" * 72)
    print("FOUR-DATASET TOTALS")
    print("=" * 72)
    tot_c = tot_p = tot_f = 0
    for label, checks, passed, nfail, note in rows:
        if checks >= 0:
            tot_c += checks
            tot_p += passed
            tot_f += nfail
        print("%-30s checks=%-4s PASS=%-4s FAIL=%-4s %s"
              % (label, checks, passed, nfail, note))
    print("-" * 72)
    print("TOTAL: %d checks, %d passed, %d failed" % (tot_c, tot_p, tot_f))
    print("=" * 72)
    if failed:
        print("FAILED SUITES: %s" % ", ".join(failed))
        return 1
    print("ALL SUITES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
