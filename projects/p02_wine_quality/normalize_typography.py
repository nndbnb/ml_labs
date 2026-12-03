"""Normalize typography in prose; write a separate UTF-8 copy by default."""

import argparse
import json
from pathlib import Path


REPLACEMENTS = str.maketrans({
    "\u00a0": " ", "\u202f": " ",
    "«": '"', "»": '"', "“": '"', "”": '"', "„": '"',
    "‘": "'", "’": "'", "‚": "'",
    "—": "-", "–": "-", "‑": "-", "…": "...",
})


def normalize(text):
    return text.translate(REPLACEMENTS)


def convert(text, suffix):
    if suffix == ".ipynb":
        notebook = json.loads(text)
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") in {"markdown", "raw"}:
                source = cell.get("source", "")
                if isinstance(source, list):
                    cell["source"] = [normalize(line) for line in source]
                else:
                    cell["source"] = normalize(source)
        return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    return normalize(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="UTF-8 .md, .txt or .ipynb file")
    parser.add_argument("--output", type=Path, help="New output path")
    args = parser.parse_args()
    source = args.path
    if source.suffix.lower() not in {".md", ".txt", ".ipynb"}:
        parser.error("Supported extensions: .md, .txt, .ipynb")
    output = args.output or source.with_name(source.stem + ".normalized" + source.suffix)
    if output.resolve() == source.resolve():
        parser.error("Output must differ from source")
    result = convert(source.read_text(encoding="utf-8"), source.suffix.lower())
    # Exclusive creation prevents overwriting an existing file.
    with output.open("x", encoding="utf-8", newline="") as stream:
        stream.write(result)
    print(output)


if __name__ == "__main__":
    main()
