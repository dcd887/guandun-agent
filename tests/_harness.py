# -*- coding: utf-8 -*-
"""Shared test harness for the dataset suites.

ASCII-only on purpose: all Chinese/product-name fixtures live in tests/data/*.json
and are read as UTF-8 data, so no shell codepage can mangle them.

Every check() call must be backed by a real call into the code under test.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def setup():
    """Force UTF-8 stdout and put the project root on sys.path."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return ROOT


def load_json(name):
    with open(os.path.join(HERE, "data", name), encoding="utf-8") as f:
        return json.load(f)


def load_data_json(name):
    with open(os.path.join(ROOT, "data", name), encoding="utf-8") as f:
        return json.load(f)


class Suite:
    def __init__(self, title):
        self.title = title
        self.n = 0
        self.passed = 0
        self.failed = []
        print("=" * 70)
        print("SUITE %s" % title)
        print("=" * 70)

    def group(self, label):
        print("-- %s" % label)

    def check(self, name, cond, detail=""):
        self.n += 1
        ok = bool(cond)
        if ok:
            self.passed += 1
        else:
            self.failed.append(name)
        print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name,
                               ("  " + detail) if detail else ""))

    def finish(self):
        print("")
        print("-" * 70)
        print("SUITE %s: checks=%d PASS %d / FAIL %d"
              % (self.title, self.n, self.passed, len(self.failed)))
        if self.failed:
            print("FAILED:")
            for f in self.failed:
                print("  - %s" % f)
        print("-" * 70)
        return 1 if self.failed else 0


def grams(text):
    """Character 2-grams of the non-punctuation part of a string."""
    import re
    x = re.sub(r"[\s\W_]+", "", text.lower())
    return {x[i:i + 2] for i in range(max(0, len(x) - 1))}
