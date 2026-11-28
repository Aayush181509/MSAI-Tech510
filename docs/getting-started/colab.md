# How to Use Google Colab

**Google Colab** is a free website from Google where you can write and run Python **in your browser**. Nothing to install, it works on any laptop, and your work is saved in Google Drive.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

Installing Python on your own laptop is like **building your own kitchen**. Colab is like a **fully equipped hotel kitchen** you can use for free: the stove, the pots and the spices (Python, Pandas, Matplotlib…) are already there. You just walk in and cook.

</div>

## 1. Open a course notebook

1. Go to any session page on this site.
2. Click the orange **Open in Colab** badge at the top.
3. Sign in with your Google account (use your university one if you have it).
4. Click **File → Save a copy in Drive**. ⚠️ **Do this first!** Otherwise your changes are not saved.

## 2. The two kinds of cells

| Cell type | Looks like | What it does |
|---|---|---|
| **Text (Markdown)** | Normal formatted text | Explanations, headings, your interpretation |
| **Code** | Grey box with a ▶️ button | Python that runs when you press play |

## 3. Running code

- Click inside a code cell and press **Shift + Enter**. The cell runs and Colab moves to the next one.
- Or click the ▶️ button on the left of the cell.
- A number like `[3]` appears next to the cell: it was the 3rd cell you ran.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Golden rule: run from the top</p>

Notebooks have **memory**. If cell 5 uses something created in cell 2, you must run cell 2 first. When things get confusing, use **Runtime → Restart and run all**.

</div>

## 4. Adding your own cells

- **+ Code** adds a code cell; **+ Text** adds a text cell (buttons at the top).
- Write your interpretation in text cells. Graders love a line like **"What this tells us: …"** after each result.

## 5. Uploading your own data (for your project)

**Option A — Upload (quick, temporary):**

```python
from google.colab import files
uploaded = files.upload()          # choose your CSV file
import pandas as pd
df = pd.read_csv("your_file.csv")
```

Uploaded files disappear when the session ends. Upload again next time.

**Option B — Google Drive (permanent):**

```python
from google.colab import drive
drive.mount("/content/drive")
df = pd.read_csv("/content/drive/MyDrive/TECH510/your_file.csv")
```

## 6. When things go wrong

| You see | It usually means | Fix |
|---|---|---|
| `NameError: name 'pd' is not defined` | The setup cell has not been run | Run the cells from the top |
| `FileNotFoundError` | Wrong file name or path | Check the spelling, or upload the file again |
| `KeyError: 'Amount'` | The column name is wrong | Print `df.columns` and copy the exact name |
| `SyntaxError` | A typo: a missing bracket, quote or colon | Look at the line with the `^` arrow |
| The cell runs forever `[*]` | It is still computing, or stuck | **Runtime → Interrupt execution** |

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Read errors from the bottom</p>

Error messages look scary, but the **last line** usually tells you exactly what's wrong. Copy it into Google or ask an AI assistant to explain it. See the bonus page **[AI Assistants for Data Analysis](../Tech510/b1_ai_tools.md)**.

</div>

## 7. Submitting notebooks

Most assignments ask for a `.ipynb` file:

1. **Runtime → Restart and run all**, so every output is visible and in order.
2. **File → Download → Download .ipynb**.
3. Upload that file to the course portal.

## Useful keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Shift + Enter` | Run the cell, move to the next one |
| `Ctrl/Cmd + Enter` | Run the cell, stay on it |
| `Ctrl/Cmd + M  B` | New code cell below |
| `Ctrl/Cmd + M  M` | Turn the cell into text |
| `Ctrl/Cmd + /` | Comment / uncomment lines |
| `Tab` | Autocomplete names (try `df.` then Tab!) |
