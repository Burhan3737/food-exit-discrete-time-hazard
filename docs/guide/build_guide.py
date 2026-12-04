"""Build docs/guide/feature_guide.md into feature_guide.pdf and print the page count.

Usage: python docs/guide/build_guide.py
Needs pandoc and Microsoft Edge (headless print-to-PDF); pypdf, if installed, for the page count.
"""
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def build() -> Path:
    md, html, pdf = HERE / "feature_guide.md", HERE / "feature_guide.html", HERE / "feature_guide.pdf"
    subprocess.run(["pandoc", md.name, "-s", "-f", "markdown", "-t", "html5", "-c", "guide.css",
                    "--metadata", "pagetitle=Feature guide", "-o", html.name],
                   check=True, cwd=HERE)
    try:
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True)
    finally:
        html.unlink()
    return pdf


if __name__ == "__main__":
    out = build()
    try:
        from pypdf import PdfReader
        print(f"{len(PdfReader(str(out)).pages)} pages -> {out}")
    except ImportError:
        print(f"built -> {out}")
