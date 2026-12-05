# Notebook Style Guide (TECH 510)

Every notebook in this folder does two jobs:

1. A Google Colab notebook students open and run.
2. The source of a documentation page (`make convert-all` executes it and turns it into Markdown under `docs/Tech510/`).

So write for both. The notes below keep them consistent and readable for students who are new to programming.

## Audience

Master's in Social Innovation and Entrepreneurship (MSIE) students with little
or no programming background. Assume they have used Excel and a smartphone,
not a terminal.

- Explain every new term the first time it appears, in a line of plain English.
- Give the everyday comparison before the code. Prefer Nepali everyday life: momo shops, tea stalls,
  eSewa/Khalti, Dashain shopping, microbuses, Chitlang homestays, cooperatives
  (sahakari), kirana pasal, NEA electricity bills, SEE exam results.
- Small steps: one idea per code cell, 1–6 lines of code per cell.
- Comment code in plain English. Avoid clever one-liners.
- Treat errors as normal. Show a common one on purpose and explain how to read it.

## Page layout (in this order)

1. `# Session X.Y: Title`, the Open in Colab badge, and one or two sentences on the main idea.
2. A `note` box titled "Learning goals", taken from the syllabus session outcomes.
3. A sentence linking to the previous and next session.
4. `## Setup` with the setup cell (copy it exactly).
5. The teaching sections. Usually: heading, an everyday comparison where it helps, a little code, a "Before you run it" question, then an exercise with a hidden answer. Not every section needs every part.
6. `## Class activity: <name>` with an `activity` box titled "In class (N minutes)".
7. `## Common mistakes` with a `warning` box titled "Watch out for".
8. `## Check your understanding`: 3 to 5 questions, with answers in `<details>`.
9. `## Linking to the assignment: <task>`: what the graded task asks, plus a checklist that follows the rubric.
10. `## Further reading`: the syllabus readings plus a few free links.
11. `## Vocabulary`: a small table of the new terms.

## Writing style

- No emojis or pictographic symbols anywhere, including code comments and chart titles.
- Avoid em dashes. Use a full stop, comma, colon or brackets instead.
- Write the way you'd explain it in class: plain, direct, with contractions. Bold only for key terms the first time they appear.
- Avoid filler such as "Let's dive in", "Good news", "Don't panic", "Golden rule", "Key takeaway" or "superpower", and keep exclamation marks rare.
- Don't force everything into lists of three or into "**Label:** text" bullets. Short paragraphs are fine.

## Boxes (admonitions)

Use HTML divs so the boxes render in both Colab and MkDocs. Leave a blank line after the opening tag and before the closing tag, so the markdown inside is rendered.

```html
<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way</p>

A DataFrame is like the khata (ledger) at a kirana pasal ...

</div>
```

| Class | Title to use | Colour |
|---|---|---|
| `note` | Learning goals, or a key definition | blue |
| `analogy` | Think of it this way | saffron |
| `predict` | Before you run it | purple |
| `activity` | In class (N minutes) | green |
| `warning` | Watch out for | orange |
| `danger` | Ethics, privacy, serious mistakes | red |
| `tip` | Tip, or a short plain title | green |
| `fix` | Correction to the syllabus | red outline |

Hidden answers work in both Colab and MkDocs:

```html
<details markdown="1">
<summary>Show answer</summary>

The answer, with code if needed.

</details>
```

## Writing a new notebook

Drafts are easiest to write as Markdown, where ```` ```python ```` blocks become code cells, ```` ```py ```` blocks stay as display-only code, and two blank lines start a new text cell. Convert the draft and build the page with:

```bash
scripts/md_to_notebook.sh draft.md notebooks/NAME.ipynb
make convert NOTEBOOK=notebooks/NAME.ipynb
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
# Setup: run this cell first (Shift + Enter). You don't need to understand it yet.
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
