"""Build Voxt's noun table from go-ego/gse v1.3.4 data/dict/zh/s_1.txt.

Run from Voxt with python3 scripts/chinese-terms.py /path/to/s_1.txt.
Rows are sorted by word for binary search in the embedded text.
"""

import re
import sys
from pathlib import Path


def main(source: Path) -> None:
    words = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        word, count, tag = fields
        if not (tag.startswith("n") or tag == "vn"):
            continue
        if re.fullmatch("[一-鿿]{2,8}", word) and float(count) >= 3:
            words[word] = min(int(float(count)), 65535)

    with Path("internal/learn/chinese_terms.txt").open("w", encoding="utf-8") as out:
        for word, frequency in sorted(words.items()):
            out.write(f"{word}\t{frequency}\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
