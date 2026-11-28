# Notebook Style Guide — TECH 510

Every notebook in this folder is **two things at once**:

1. A Google Colab notebook students open and run.
2. The source of a documentation page (`make convert-all` executes it and turns it into Markdown under `docs/Tech510/`).

So write for both. These rules keep the notebooks consistent, friendly for
non-technical learners, and good-looking on the MkDocs site.

## Audience

Master's in AI students with **little or no programming background**. Assume
they have used Excel and a smartphone, not a terminal.

- Explain every new word the first time it appears (plain English, one line).
- Analogy **before** code. Prefer Nepali everyday life: momo shops, tea stalls,
  eSewa/Khalti, Dashain shopping, microbuses, Chitlang homestays, cooperatives
  (sahakari), kirana pasal, NEA electricity bills, SEE exam results.
- Small steps: one idea per code cell, 1–6 lines of code per cell.
- Comment code in plain English. Avoid clever one-liners.
- Never shame errors. Show a common error on purpose and explain how to read it.

## Page skeleton (in this order)

1. `# Session X.Y — Title` plus the Open in Colab badge plus a one-sentence "big idea".
2. **🎯 Learning goals** (`note` box) taken from the syllabus session outcomes.
3. **🧭 Where we are** — one line linking to the previous and next session.
4. **▶️ Setup cell** — imports and the `load_data()` helper (copy it exactly).
5. **Concept sections** (repeat): heading → 🍛 analogy box → tiny code → 🤔 predict-before-you-run → ✍️ your turn exercise with a hidden solution.
6. **🎲 Class activity** — a non-computer or pair activity for the classroom.
7. **⚠️ Common mistakes** box.
8. **✅ Quick quiz** — 3–5 questions, answers in `<details>`.
9. **📝 Assignment connection** — what the graded task asks, a checklist mapped to the rubric.
10. **📚 Go further** — the readings from the syllabus plus 1–3 free external links.
11. **🗣️ New words** — a small glossary table.

## Boxes (admonitions)

Use HTML divs, so they render in both Colab and MkDocs. **Keep a blank line
after the opening tag and before the closing tag**, so the markdown inside is rendered.

```html
<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

A **DataFrame** is like the khata (ledger) at a kirana pasal ...

</div>
```

| Class | Use for | Colour |
|---|---|---|
| `note` | Learning goals, key definitions | blue |
| `analogy` | Everyday Nepali analogies | saffron |
| `predict` | "Predict before you run" | purple |
| `activity` | Class activities / games | green |
| `warning` | Common mistakes | orange |
| `danger` | Ethics, privacy, really bad mistakes | red |
| `tip` | Shortcuts, pro tips | green |
| `fix` | Corrections to the printed syllabus | red-outline |

Hidden answers (work in Colab and MkDocs):

```html
<details markdown="1">
<summary>👀 Show answer</summary>

The answer, with code if needed.

</details>
```

## Code rules

- Every cell must **run without errors** top to bottom (the docs build executes them).
  Exercise cells contain a hint comment and a harmless line such as `# your code here`.
- To show an error on purpose, wrap it in `try/except` and print the message.
- Use `load_data("file.csv")` for datasets. It reads `../data/` locally and the
  GitHub copy in Colab.
- Keep outputs short: use `.head()`, and avoid printing 500 rows.
- Charts: always give a title, axis labels with units (NPR, nights, %), and call `plt.show()`.
- Random things: always set `random_state=42` / `np.random.seed(42)`.

## Setup cell (copy exactly)

```python
# ▶️ SETUP — just run this cell (Shift + Enter). No need to understand it yet.
import os
import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/Aayush181509/MSAI-Tech510/main/data/"

def load_data(name):
    """Load a course dataset: local copy if present, otherwise from GitHub (Colab)."""
    local_path = os.path.join("..", "data", name)
    return pd.read_csv(local_path if os.path.exists(local_path) else DATA_URL + name)
```

## Colab badge

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/FILE.ipynb)
```

The GitHub repository must be **public** for Colab links and `DATA_URL` to work.

## Datasets (all synthetic, see `data/README.md`)

| File | Story | Used in |
|---|---|---|
| `wallet_invoices.csv` | eSewa/Khalti style bill payments | 1.2 |
| `wallet_invoices_messy.csv` | Same, but dirty | 1.3 |
| `school_results.csv` | School exam results (unseen lab) | 1.5 |
| `chitlang_homestay.csv` | Homestay bookings in Chitlang | 2.1–2.4 |
| `momo_shop_sales.csv` | Daily momo shop sales | 2.2, 3.2 regression |
| `chitlang_wine_sales.csv` | Monthly wine & cheese sales (unseen lab) | 2.5 |
| `cooperative_loans.csv` | Sahakari loan repayment (late or not) | 3.1–3.2 classification |
| `supermarket_customers.csv` | Customers for segmentation | 3.2 clustering |
