"""
Download the Federalist Papers from Project Gutenberg and split into
individual text files, one per essay, saved to data/federalist/.

Source: https://www.gutenberg.org/ebooks/18
"""

import re
import urllib.request
from pathlib import Path

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/18/pg18.txt"
OUT_DIR = Path("data/federalist")

def roman_to_int(s: str) -> int:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    result, prev = 0, 0
    for c in reversed(s):
        curr = vals[c]
        result += curr if curr >= prev else -curr
        prev = curr
    return result


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading from {GUTENBERG_URL}...")
    with urllib.request.urlopen(GUTENBERG_URL) as resp:
        text = resp.read().decode("utf-8")
    text = text.replace("\r\n", "\n")  # Gutenberg uses CRLF
    print(f"Downloaded {len(text):,} characters.")

    # Each essay begins with a line matching "No. <ROMAN>."
    pattern = re.compile(r"\nNo\. ([IVXLC]+)\.\n")
    matches = list(pattern.finditer(text))
    print(f"Found {len(matches)} essays.")

    for i, match in enumerate(matches):
        roman = match.group(1)
        num = roman_to_int(roman)
        start = match.start() + 1  # skip leading \n
        end = matches[i + 1].start() + 1 if i + 1 < len(matches) else len(text)
        essay_text = text[start:end].strip()
        out_path = OUT_DIR / f"federalist_{num:02d}.txt"
        out_path.write_text(essay_text)

    print(f"Saved {len(matches)} files to {OUT_DIR}/")


if __name__ == "__main__":
    main()
