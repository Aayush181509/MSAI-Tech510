#!/usr/bin/env bash
# Convert a Markdown draft (jupytext "md" format) into a Colab-ready .ipynb.
#   ```python blocks   -> code cells
#   ```py blocks       -> stay as display-only code inside markdown
#   two blank lines    -> start a new markdown cell
# Usage: scripts/md_to_notebook.sh draft.md notebooks/NAME.ipynb
set -euo pipefail
src="$1"; out="$2"
"$(dirname "$0")/../.venv/bin/jupytext" --from md --to ipynb --set-kernel python3 -o "$out" "$src"
# Strip jupytext metadata so the notebook is a plain Colab notebook
"$(dirname "$0")/../.venv/bin/python" - "$out" <<'PY'
import json, sys
p = sys.argv[1]
nb = json.load(open(p))
nb["metadata"].pop("jupytext", None)
nb["metadata"]["colab"] = {"provenance": [], "toc_visible": True}
for c in nb["cells"]:
    c.get("metadata", {}).clear()
json.dump(nb, open(p, "w"), indent=1, ensure_ascii=False)
PY
