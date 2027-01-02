"""Build Voxt's English word list from Webster's Second International.

The list is the public domain web2 that macOS and BSD ship.
Run from Voxt with python3 scripts/english-words.py /usr/share/dict/words.
Names, which web2 writes with a capital, are left out. The file starts with
a newline so that each word is found between two.
"""

import re
import sys
from pathlib import Path


def main(source: Path) -> None:
    words = sorted(
        {
            word
            for word in source.read_text(encoding="utf-8").splitlines()
            if re.fullmatch("[a-z]{3,24}", word)
        }
    )
    with Path("internal/learn/english_words.txt").open("w", encoding="utf-8") as out:
        out.write("\n" + "".join(f"{word}\n" for word in words))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
