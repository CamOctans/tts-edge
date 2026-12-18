"""Embed the 4 real A100 L5 MATH-500 showcase search trees into app/tree_visualizer.html
so opening app/tree_visualizer.html offline via file:/// works with zero CORS issues.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    html_path = root / "app/tree_visualizer.html"
    showcase_path = root / "app/showcase_trees.json"

    html = html_path.read_text(encoding="utf-8")
    showcase = json.loads(showcase_path.read_text(encoding="utf-8"))

    # Safely serialize JSON for embedding inside <script> (escape </script>)
    payload = json.dumps(showcase, ensure_ascii=False).replace("</", "<\\/")

    pattern = re.compile(r"const BUILTIN_DEMO = \[.*?\];\s*\n\s*let records = BUILTIN_DEMO;", re.DOTALL)
    replacement = f"const BUILTIN_DEMO = {payload};\n\n    let records = BUILTIN_DEMO;"
    new_html, n_subs = pattern.subn(replacement, html, count=1)
    assert n_subs == 1, "Could not locate BUILTIN_DEMO block in tree_visualizer.html"

    html_path.write_text(new_html, encoding="utf-8")
    print(f"Embedded {len(showcase)} real L5 search trees into {html_path} ({len(new_html):,} bytes)")


if __name__ == "__main__":
    main()
