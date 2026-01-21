import argparse
import json
import re
from pathlib import Path

from PyPDF2 import PdfReader


def _clean_text(text: str) -> str:
    if not text:
        return ""
    # Normalize whitespace while preserving sentence boundaries roughly
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_profile(pdf_path: Path, pages: int, max_chars: int) -> dict:
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    extracted_parts: list[str] = []
    for i in range(min(pages, total_pages)):
        page = reader.pages[i]
        extracted_parts.append(page.extract_text() or "")

    text = _clean_text("\n\n".join(extracted_parts))
    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"

    meta = {}
    try:
        if reader.metadata:
            meta = {k: str(v) for k, v in reader.metadata.items() if v is not None}
    except Exception:
        meta = {}

    return {
        "file": pdf_path.as_posix(),
        "pages": total_pages,
        "metadata": meta,
        "sample_text": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract quick text samples from PDFs.")
    parser.add_argument("--dir", default="files", help="Directory containing PDFs.")
    parser.add_argument("--pages", type=int, default=2, help="How many first pages to extract.")
    parser.add_argument("--chars", type=int, default=900, help="Max chars in sample_text.")
    parser.add_argument("--output", default="", help="Optional output JSONL path.")

    args = parser.parse_args()
    root = Path(args.dir).resolve()
    if not root.exists():
        raise SystemExit(f"Directory not found: {root}")

    pdfs = sorted(root.rglob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found under: {root}")

    out_lines: list[str] = []
    for pdf in pdfs:
        try:
            profile = extract_pdf_profile(pdf, pages=args.pages, max_chars=args.chars)
            out_lines.append(json.dumps(profile, ensure_ascii=False))
        except Exception as exc:
            out_lines.append(
                json.dumps(
                    {
                        "file": pdf.as_posix(),
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    ensure_ascii=False,
                )
            )

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    else:
        print("\n".join(out_lines))


if __name__ == "__main__":
    main()

