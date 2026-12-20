"""Check the original-archive files named in inputs.sha256 against their SHA-256.

  cd E1_text_vs_image/inputs && python3 verify_inputs.py ../../original_archive

Run benchmarks/fetch_benchmarks.sh first: it restores the snippet table. Rendered code images (images/...) are not
part of the package because they show the benchmark code; they are counted, not treated as errors."""
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
problems, images = [], 0
for line in Path("inputs.sha256").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    f = root / rel
    if not f.is_file():
        if rel.startswith("images/"):
            images += 1
        else:
            problems.append(f"missing: {rel}")
    elif hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        problems.append(f"SHA-256 differs: {rel}")
print("\n".join(problems + [f"{images} rendered images listed but not shipped"]))
print("INPUTS_OK" if not problems else "INPUTS_FAILED")
sys.exit(1 if problems else 0)
