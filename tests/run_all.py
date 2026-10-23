# -*- coding: utf-8 -*-
"""一键回归：python tests/run_all.py

覆盖两个部分（均不依赖外部 API Key）：
  - tests/test_relevance.py  检索相关性下限 / 冲突组标注 / 无关结果率
  - tests/test_security.py   6 层安全防御 / 日志与缓存脱敏
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITES = ["test_relevance.py", "test_security.py"]


def main() -> int:
    failed = []
    for s in SUITES:
        print("=" * 70)
        print("RUN", s)
        print("=" * 70)
        rc = subprocess.call([sys.executable, os.path.join(HERE, s)])
        print("")
        if rc != 0:
            failed.append(s)
    print("=" * 70)
    if failed:
        print("FAILED suites:", ", ".join(failed))
        return 1
    print("ALL SUITES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
