# How to Use Google Colab

Google Colab is a free website from Google where you can write and run Python in your browser. You don't install anything, it works on any laptop, and your notebooks are saved to your Google Drive.

If installing Python on your own laptop is like building your own kitchen, Colab is like being handed a hotel kitchen that's already stocked. Python, Pandas, Matplotlib and the rest are already there, so you can start cooking straight away.

## Opening a course notebook

1. Go to any session page on this site.
2. Click the **Open in Colab** badge at the top.
3. Sign in with your Google account (your university account if you have one).
4. Click **File → Save a copy in Drive** before you change anything. If you skip this, your changes won't be saved.

## Text cells and code cells

A notebook has two kinds of cells. Text cells hold explanations and headings, and later your own interpretation of the results. Code cells are the grey boxes with a play button on the left: they run Python when you press play.

## Running code

Click inside a code cell and press **Shift + Enter**. The cell runs and Colab moves to the next one. You can also click the play button. A number such as `[3]` appears next to the cell afterwards, meaning it was the third cell you ran.

<div class="admonition tip" markdown="1">
<p class="admonition-title">Run cells from the top</p>

A notebook remembers what you've already run. If cell 5 uses something created in cell 2, cell 2 has to run first. When things stop making sense, use **Runtime → Restart and run all** to start clean.

</div>

## Adding your own cells

The **+ Code** and **+ Text** buttons at the top add new cells. Use text cells to write what each result means. A sentence starting "What this tells us:" after each output goes a long way when your work is graded.

## Uploading your own data

For a quick upload (the file disappears when the session ends):

```python
from google.colab import files
uploaded = files.upload()          # choose your CSV file
import pandas as pd
df = pd.read_csv("your_file.csv")
```

To keep files between sessions, put them in Google Drive and mount it:

```python
from google.colab import drive
drive.mount("/content/drive")
df = pd.read_csv("/content/drive/MyDrive/TECH510/your_file.csv")
```

## When something goes wrong

| You see | It usually means | What to do |
|---|---|---|
| `NameError: name 'pd' is not defined` | The setup cell hasn't been run | Run the cells from the top |
| `FileNotFoundError` | The file name or path is wrong | Check the spelling, or upload the file again |
| `KeyError: 'Amount'` | The column name is wrong | Print `df.columns` and copy the exact name |
| `SyntaxError` | A typo: a missing bracket, quote or colon | Look at the line the `^` points to |
| The cell shows `[*]` for a long time | It's still running, or it's stuck | **Runtime → Interrupt execution** |

Error messages look alarming at first, but the last line usually says what went wrong. If it still doesn't make sense, paste that line into a search engine or an AI assistant. The [AI Assistants for Data Analysis](../Tech510/b1_ai_tools.md) page explains how to do that well.

## Submitting a notebook

Most assignments ask for an `.ipynb` file:

1. Choose **Runtime → Restart and run all**, so every output is visible and in order.
2. Choose **File → Download → Download .ipynb**.
3. Upload that file to the course portal.

## Keyboard shortcuts

| Shortcut | What it does |
|---|---|
| `Shift + Enter` | Run the cell and move to the next one |
| `Ctrl/Cmd + Enter` | Run the cell and stay on it |
| `Ctrl/Cmd + M  B` | Add a code cell below |
| `Ctrl/Cmd + M  M` | Turn the cell into a text cell |
| `Ctrl/Cmd + /` | Comment or uncomment lines |
| `Tab` | Autocomplete (type `df.` and press Tab) |
