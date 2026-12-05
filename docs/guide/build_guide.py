"""Build the team guides in docs/guide/ (<name>.md -> <name>.pdf) and print their page counts.

Usage: python docs/guide/build_guide.py [name ...]   (default: feature_guide modelling_roadmap)
Needs pandoc and Microsoft Edge (headless print-to-PDF); pypdf, if installed, for the page count.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
DEFAULT = ("feature_guide", "modelling_roadmap")


def build(name: str) -> Path:
    md, html, pdf = HERE / f"{name}.md", HERE / f"{name}.html", HERE / f"{name}.pdf"
    subprocess.run(["pandoc", md.name, "-s", "-f", "markdown", "-t", "html5", "--mathml", "-c", "guide.css",
                    "--metadata", f"pagetitle={name}", "-o", html.name],
                   check=True, cwd=HERE)
    try:
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True)
    finally:
        html.unlink()
    return pdf


if __name__ == "__main__":
    for name in sys.argv[1:] or DEFAULT:
        out = build(name)
        try:
            from pypdf import PdfReader
            print(f"{len(PdfReader(str(out)).pages)} pages -> {out}")
        except ImportError:
            print(f"built -> {out}")
