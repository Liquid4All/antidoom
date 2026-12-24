"""Loop detector shared by all analyses: the reply ends inside a repetition, or a line repeats >=4 times."""
import re
from collections import Counter


def is_loop(text: str) -> bool:
    t = text.rstrip()
    tail = t[-600:]
    for n in range(6, 200):
        if re.search(r"(.{%d})\1{3,}$" % n, tail, re.S):
            return True
    for n in range(8, 300):
        m = re.search(r"(.{%d})\1{3,}" % n, t, re.S)
        if m and len(m.group(0)) >= 60:
            return True
    lines = [line.strip() for line in t.splitlines() if len(line.strip()) > 10]
    if lines and Counter(lines).most_common(1)[0][1] >= 4:
        return True
    sents = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", t) if len(s.strip()) > 15]
    return bool(sents) and Counter(sents).most_common(1)[0][1] >= 4
