"""Post hoc count of exact decoded first tokens in the two C prompt banks."""
import ast
import csv
from collections import Counter
from pathlib import Path

path = (Path(__file__).resolve().parents[1] / "projects/cls7b/transfer"
        / "matrix_exp/source_final/trials.csv")
counts, errors = Counter(), Counter()
with path.open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        if row["arm"] not in ("C0", "C1"):
            continue
        counts[row["arm"], row["rev"]] += 1
        token = ast.literal_eval(row["top"])  # Preserve spaces and newlines.
        if token != " " + row["truth"]:
            errors[token] += 1

if counts != {(arm, rev): 160 for arm in ("C0", "C1") for rev in ("0", "1")}:
    raise ValueError(f"Unexpected bank and mapping counts: {counts}")
result = (sum(counts.values()), sum(errors.values()), errors[" ?"], errors[" ?\n"])
if result != (640, 323, 93, 225):
    raise ValueError(f"Unexpected counts: {result}")
print(f"Individual predictions {result[0]}, incorrect first tokens {result[1]}")
for token in (" ?", " ?\n"):
    print(repr(token), errors[token])
print("Combined", result[2] + result[3])
