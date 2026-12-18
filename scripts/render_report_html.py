"""Render report/capstone_paper.md into a publication-grade A4 academic HTML & PDF.

Features:
  - Preserves LaTeX math ($$...$$ and $...$) cleanly across Markdown parsing (no _ or * mangling).
  - Chinese + English classic academic journal typography (三线表 three-line tables, Songti/Times/Georgia serif, A4 pagination).
  - Embeds local PNG figures as base64 data URIs so report/capstone_paper.html is 100% self-contained.
  - Invokes headless Chrome/Edge (if available) to generate print-ready report/capstone_paper.pdf.
"""

from __future__ import annotations

import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "report/capstone_paper.md"
HTML_PATH = ROOT / "report/capstone_paper.html"
PDF_PATH = ROOT / "report/capstone_paper.pdf"


def _protect_math_and_code(md_text: str) -> tuple[str, dict[str, str]]:
    """Temporarily replace code blocks, inline code, display math, and inline math with placeholders."""
    store: dict[str, str] = {}
    counter = 0

    def _put(prefix: str, val: str) -> str:
        nonlocal counter
        key = f"ZZPLACEHOLDER{prefix}{counter}ZZ"
        store[key] = val
        counter += 1
        return key

    # 1. Protect fenced code blocks first so $ inside code is untouched
    md_text = re.sub(r"```[\s\S]*?```", lambda m: _put("FENCE", m.group(0)), md_text)
    # 2. Protect inline code spans
    md_text = re.sub(r"`[^`\n]+`", lambda m: _put("CODE", m.group(0)), md_text)
    # 3. Protect display math $$...$$
    md_text = re.sub(
        r"\$\$([\s\S]+?)\$\$",
        lambda m: _put("DMATH", f'<div class="math-display">$${html.escape(m.group(1))} $$</div>'),
        md_text,
    )
    # 4. Protect inline math $...$ (avoid matching escaped \$ or currency like $100)
    md_text = re.sub(
        r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)(?<!\\)\$",
        lambda m: _put("IMATH", f'<span class="math-inline">${html.escape(m.group(1))}$</span>'),
        md_text,
    )

    # 4.5 Protect escaped asterisks \* so bold spans like **Macro-A\*** match cleanly
    md_text = md_text.replace(r"\*", _put("ESCSTAR", "*"))

    # 5. Convert **bold** reliably even when adjacent to CJK punctuation (CommonMark quirk fix!)
    md_text = re.sub(r"\*\*((?:[^*\n]|\*(?!\*))+?)\*\*", r"<strong>\1</strong>", md_text)

    # Restore fenced & inline code so markdown-it renders them normally
    for key, val in list(store.items()):
        if "FENCE" in key or "CODE" in key:
            md_text = md_text.replace(key, val)
            del store[key]

    return md_text, store


def _embed_figures(html_body: str, base_dir: Path) -> str:
    """Embed relative PNG images as base64 data URIs and wrap figure + caption in <figure>."""
    def _repl_img(m: re.Match[str]) -> str:
        alt = m.group(1)
        src = m.group(2)
        if src.startswith(("http://", "https://", "data:")):
            return m.group(0)
        img_path = (base_dir / src).resolve()
        if img_path.exists():
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            return f'<img src="data:image/png;base64,{b64}" alt="{alt}" />'
        return m.group(0)

    html_body = re.sub(r'<img src="([^"]+)" alt="([^"]*)"\s*/?>', lambda m: _repl_img_order(m, base_dir), html_body)
    # Wrap <p><img ...><br><em>caption</em></p> into <figure class="pub-fig">
    html_body = re.sub(
        r"<p>(<img [^>]+>)\s*(?:<br\s*/?>)?\s*<em>([\s\S]*?)</em></p>",
        r'<figure class="pub-fig">\1<figcaption>\2</figcaption></figure>',
        html_body,
    )
    return html_body


def _repl_img_order(m: re.Match[str], base_dir: Path) -> str:
    src = m.group(1)
    alt = m.group(2)
    if src.startswith(("http://", "https://", "data:")):
        return m.group(0)
    img_path = (base_dir / src).resolve()
    if img_path.exists():
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" alt="{alt}" />'
    return m.group(0)


CSS = """
@page {
  size: A4;
  margin: 17mm 16mm 17mm 16mm;
  @bottom-center {
    content: counter(page) " / " counter(pages);
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-size: 8.5pt;
    color: #475569;
  }
}

* { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  background: #f1f5f9;
  color: #0f172a;
  font-family: "Noto Serif SC", "Source Han Serif SC", "Songti SC", "SimSun", "Times New Roman", Georgia, serif;
  font-size: 9.6pt;
  line-height: 1.54;
  text-rendering: optimizeLegibility;
}

.paper {
  max-width: 210mm;
  margin: 16px auto;
  padding: 19mm 17mm;
  background: #ffffff;
  box-shadow: 0 4px 28px rgba(15, 23, 42, 0.08);
  border-radius: 3px;
}

@media print {
  html, body { background: #ffffff; }
  .paper {
    max-width: none;
    margin: 0;
    padding: 0;
    box-shadow: none;
    border-radius: 0;
  }
  a { color: #0f172a; text-decoration: none; }
}

h1 {
  font-size: 16.5pt;
  line-height: 1.32;
  text-align: center;
  color: #0f172a;
  margin: 0 0 5pt 0;
  font-weight: 700;
  letter-spacing: 0.15pt;
}

.paper > p:nth-of-type(1) {
  text-align: center;
  font-family: "Times New Roman", Georgia, serif;
  font-size: 10.4pt;
  color: #334155;
  margin: 0 0 10pt 0;
}

blockquote {
  margin: 8pt 0 11pt 0;
  padding: 7.5pt 11pt;
  background: #f8fafc;
  border-left: 2.8pt solid #0284c7;
  border-radius: 0 3px 3px 0;
  font-size: 8.8pt;
  line-height: 1.48;
  color: #334155;
}
blockquote p { margin: 0; }

h2 {
  font-size: 12.4pt;
  color: #0f172a;
  border-bottom: 1.1pt solid #0f172a;
  padding-bottom: 2.5pt;
  margin: 14pt 0 7pt 0;
  page-break-after: avoid;
  break-after: avoid;
}

h3 {
  font-size: 10.6pt;
  color: #1e293b;
  margin: 10pt 0 5pt 0;
  page-break-after: avoid;
  break-after: avoid;
}

h4 {
  font-size: 9.8pt;
  color: #334155;
  margin: 8pt 0 3.5pt 0;
  page-break-after: avoid;
  break-after: avoid;
}

p {
  margin: 0 0 6pt 0;
  text-align: justify;
}

ul, ol {
  margin: 3pt 0 7pt 0;
  padding-left: 16pt;
}
li {
  margin-bottom: 2.8pt;
  text-align: justify;
}

hr {
  border: none;
  border-top: 0.65pt solid #cbd5e1;
  margin: 10pt 0;
}

/* Classic Academic Three-Line Tables (三线表) */
table {
  width: 100%;
  border-collapse: collapse;
  margin: 5pt 0 10pt 0;
  font-size: 8.1pt;
  line-height: 1.36;
  border-top: 1.4pt solid #0f172a;
  border-bottom: 1.4pt solid #0f172a;
}

thead {
  display: table-header-group;
}

thead th {
  border-bottom: 0.75pt solid #0f172a;
  padding: 4pt 3.8pt;
  background: #f8fafc;
  font-weight: 700;
  color: #0f172a;
  text-align: center;
}
thead th:first-child { text-align: left; }

tbody tr {
  page-break-inside: avoid;
  break-inside: avoid;
}

tbody td {
  padding: 3.3pt 3.8pt;
  border-bottom: 0.35pt solid #e2e8f0;
  vertical-align: middle;
}
tbody tr:last-child td { border-bottom: none; }
tbody tr:nth-child(even) { background: #fcfdff; }

/* Table & Algorithm captions immediately preceding tables or algorithm blocks */
p:has(> strong):has(+ table),
p:has(> strong):has(+ pre) {
  page-break-after: avoid;
  break-after: avoid;
}
p:has(> strong):has(+ table) {
  font-size: 8.9pt;
  text-align: center;
  margin: 9pt 0 3.5pt 0;
  color: #0f172a;
}
p:has(> strong):has(+ pre) {
  font-size: 9.0pt;
  margin: 9pt 0 3pt 0;
  color: #0f172a;
}

/* Table footnotes immediately following tables */
table + p > em {
  display: block;
  font-size: 8.2pt;
  line-height: 1.42;
  color: #475569;
  font-style: normal;
  margin-top: -4pt;
  margin-bottom: 8pt;
}

/* Figures */
figure.pub-fig {
  margin: 8pt 0 10pt 0;
  padding: 5pt;
  background: #ffffff;
  border: 0.6pt solid #e2e8f0;
  border-radius: 3px;
  text-align: center;
  page-break-inside: avoid;
  break-inside: avoid;
}
figure.pub-fig img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto 5pt auto;
}
figure.pub-fig figcaption {
  font-size: 8.3pt;
  line-height: 1.42;
  color: #334155;
  text-align: justify;
  padding: 0 3pt;
}

/* Algorithms & Code Blocks */
pre {
  background: #f8fafc;
  border-top: 1.1pt solid #334155;
  border-bottom: 1.1pt solid #334155;
  padding: 6.5pt 9pt;
  margin: 5pt 0 10pt 0;
  overflow: visible;
  font-family: "Cascadia Code", "JetBrains Mono", "Consolas", "Courier New", monospace;
  font-size: 7.7pt;
  line-height: 1.40;
  page-break-inside: avoid;
  break-inside: avoid;
  white-space: pre-wrap;
  word-break: break-word;
}

code {
  font-family: "Cascadia Code", "Consolas", monospace;
  font-size: 8.2pt;
  background: #f1f5f9;
  padding: 0.4pt 2.6pt;
  border-radius: 2.5px;
  color: #0f172a;
}
pre code {
  background: transparent;
  padding: 0;
  font-size: 7.6pt;
}

.math-display {
  margin: 5pt 0;
  text-align: center;
  overflow: visible;
  page-break-inside: avoid;
  break-inside: avoid;
}
.math-display .katex-display {
  margin: 0.35em 0 !important;
  font-size: 0.92em;
}
.katex {
  font-size: 1.02em;
}

a {
  color: #0369a1;
  text-decoration: none;
}
a:hover { text-decoration: underline; }
"""


def build_html() -> Path:
    raw_md = MD_PATH.read_text(encoding="utf-8")
    protected_md, math_store = _protect_math_and_code(raw_md)

    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable(["table", "strikethrough"])
    html_body = md.render(protected_md)

    for key, val in math_store.items():
        html_body = html_body.replace(key, val)

    html_body = _embed_figures(html_body, MD_PATH.parent)

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>显式经典搜索与隐式长思维链的对比研究 — 人工智能课程结课设计报告</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>{CSS}</style>
</head>
<body>
  <article class="paper">
{html_body}
  </article>
  <script>
    document.addEventListener("DOMContentLoaded", function() {{
      if (typeof renderMathInElement === "function") {{
        renderMathInElement(document.body, {{
          delimiters: [
            {{ left: "$$", right: "$$", display: true }},
            {{ left: "$", right: "$", display: false }}
          ],
          throwOnError: false,
          strict: false
        }});
      }}
    }});
  </script>
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"Generated self-contained HTML: {HTML_PATH} ({HTML_PATH.stat().st_size:,} bytes)")
    return HTML_PATH


def render_pdf(html_path: Path, pdf_path: Path) -> bool:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((c for c in candidates if c.exists()), None)
    if browser is None:
        exe = shutil.which("chrome") or shutil.which("msedge") or shutil.which("chromium")
        browser = Path(exe) if exe else None
    if browser is None:
        print("No headless Chromium/Edge found; skipped PDF export.")
        return False

    uri = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--virtual-time-budget=12000",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        uri,
    ]
    print(f"Rendering PDF via {browser.name}...")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if proc.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10_000:
        print(f"Generated publication PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
        return True
    print("PDF export failed:", proc.returncode, proc.stderr[:500])
    return False


def main() -> None:
    html_p = build_html()
    render_pdf(html_p, PDF_PATH)


if __name__ == "__main__":
    main()
