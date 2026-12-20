# Execution aid (added after the freeze, 2026-12-20; no analysis code changed): raises the csv module's field limit so
# that the unchanged independent-check scripts can read analysis/transcript_level.csv. One InternVL3.5 transcript
# (rq0_0150, sigma 4: 2,048 tokens, no end-of-sequence token) has 137,302 characters, above the default limit of
# 131,072. Afterwards the interpreter's own sitecustomize.py (if any) runs as usual.
import csv
import os
import sys

csv.field_size_limit(1 << 30)
_own = os.path.join(sys.prefix, "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}", "sitecustomize.py")
if os.path.isfile(_own) and os.path.abspath(_own) != os.path.abspath(__file__):
    exec(compile(open(_own).read(), _own, "exec"))
