# Session 1.5 — Lab: Load, Clean & Summarise an Unseen Dataset

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/05_lab_practice.ipynb)

**Big idea:** Today *you* are the analyst. You get a dataset you have never seen, and you load it, clean it, summarise it and explain what it means, using only the skills from Sessions 1.1 to 1.3.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this lab you can:

- **Consolidate** Python, NumPy and Pandas on an unseen dataset.
- **Independently load, clean and summarise** data.
- **Interpret** the results in plain language for a non-technical audience.

</div>

🧭 **Where we are:** This lab closes Module 1. You will use everything so far: Python basics (1.1), Pandas (1.2), cleaning (1.3) and CRISP-DM thinking (1.4). Next, Module 2 begins with exploratory data analysis and charts.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 How this lab works</p>

- There are **8 tasks**, from easy to harder. Each has an empty code cell for you and a hidden **👀 solution**.
- **Try first, for at least 5 minutes, before opening a solution.** Struggling a little is how learning happens.
- Work in pairs: one person types, the other reads the task and checks. Swap every two tasks.
- Stuck and falling behind? Run the **🚦 Checkpoint** cell after Task 4 to catch up with a clean dataset.

</div>

## ▶️ Setup

Run the cell below first. Click it and press **Shift + Enter**.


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

print("Ready! Pandas version:", pd.__version__)
```

    Ready! Pandas version: 3.1.1


## 📨 Mission briefing

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🏫 A message from the Makwanpur education office</p>

*"Namaste, analysts! We have collected exam results from 300 Grade 10 students in four districts: Makwanpur, Kathmandu, Dhading and Sindhuli. Before we plan next year's support classes, we need answers:*

1. *How are students doing overall in maths and science?*
2. *Do community (government) schools and institutional (private) schools perform differently?*
3. *Does extra tuition make a difference?*
4. *How many students are failing maths (below 40), and what helps students do better?*

*Our data entry team was in a hurry, so please check the data carefully before you trust it. Dhanyabad!"*

</div>

**The file:** `school_results.csv`

| Column | Meaning |
|---|---|
| `student_id` | Student code (e.g. S-5000) |
| `district` | District of the school |
| `school_type` | Community (government) or Institutional (private) |
| `gender` | Female or Male |
| `study_hours_per_day` | Self-reported study hours at home |
| `attendance_pct` | Attendance in the year, in % |
| `extra_tuition` | Yes / No: goes to private tuition classes |
| `math_score` | Maths exam score out of 100 |
| `science_score` | Science exam score out of 100 |

(This is synthetic practice data, shaped like real school data.)

## Task 1 — Load the data ⭐

Load `school_results.csv` into a DataFrame called `school` and show the first 5 rows and the shape.


```python
# ✍️ Task 1: your code here
# Hint: load_data("..."), then .head() and .shape

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
school = load_data("school_results.csv")
print("Shape:", school.shape)
school.head()
```

You should see **306 rows and 9 columns**. Interesting: the office said 300 students. Keep that in mind!

</details>

## Task 2 — Inspect: the three "first look" commands ⭐

Use `info()` and `describe()`. Then write 2 sentences in a Markdown cell: what types are the columns, and do the numbers look sensible (min, max)?


```python
# ✍️ Task 2: your code here

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
school.info()
school.describe().round(1)
```

**What this tells us:** Five columns are text and four are numbers, which is correct. Scores are between about 10 and 100 and attendance is between 55% and 100%, so there are no impossible values like 150 or −5. But `attendance_pct` and `science_score` have fewer values than the other columns, so some are missing.

</details>

## Task 3 — Find the dirt 🕵️ ⭐⭐

Measure the problems before fixing them:

1. How many **missing values** are in each column?
2. How many **duplicate rows** are there?
3. Are the text columns consistent? Check `school_type`, `gender`, `district` and `extra_tuition` with `value_counts()`.


```python
# ✍️ Task 3: your code here

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
print(school.isna().sum())
print("Duplicate rows:", school.duplicated().sum())

for col in ["district", "school_type", "gender", "extra_tuition"]:
    print(school[col].value_counts(), "\n")
```

**Findings:** 6 duplicate rows (306 − 6 = 300, matching the office's count ✅), 16 missing `attendance_pct` and 8 missing `science_score` (some of these are inside the duplicates). The text columns are already consistent, which is good news.

</details>

## Task 4 — Clean ⭐⭐

Create a cleaned copy called `clean`:

1. Remove the duplicates.
2. Decide what to do with missing **attendance** and missing **science** scores, and **write down why**.

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Think before you code</p>

Attendance is a "background" fact about the student, and the median is a reasonable typical value. Science score is an *outcome* we want to compare. Should both be treated the same way?

</div>


```python
# ✍️ Task 4: your code here
# Hint: .copy(), drop_duplicates(), fillna(...median()), dropna(subset=[...])

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
clean = school.drop_duplicates().copy()

# Attendance: fill with the median, because it's a background fact and only ~5% is missing
median_att = clean["attendance_pct"].median()
clean["attendance_pct"] = clean["attendance_pct"].fillna(median_att)

# Science: drop those few rows, because a guessed score would change the results we report
clean = clean.dropna(subset=["science_score"])

print("Rows after cleaning:", len(clean))
print(clean.isna().sum().sum(), "missing values left")
```

**Justification (example):** *"6 duplicate rows were removed. 15 missing attendance values (5%) were filled with the median (80%) because attendance is used only as a background factor. 8 students without a science score were removed, because inventing exam scores would distort the comparisons."* Another reasonable choice is to keep those 8 students for maths-only questions. Any choice is fine **if you justify it**.

</details>

### 🚦 Checkpoint

Run this cell whatever happened above. It builds the official clean dataset so everyone continues from the same point.


```python
# 🚦 CHECKPOINT — the reference cleaning, so everyone has the same `clean` table
school = load_data("school_results.csv")
clean = school.drop_duplicates().copy()
clean["attendance_pct"] = clean["attendance_pct"].fillna(clean["attendance_pct"].median())
clean = clean.dropna(subset=["science_score"])
print("Clean dataset:", clean.shape, "| missing values left:", clean.isna().sum().sum())
```

    Clean dataset: (292, 9) | missing values left: 0


## Task 5 — Summarise the whole class ⭐⭐

Answer the office's **question 1**: what are the average, median, lowest and highest scores in maths and science? Round to 1 decimal.


```python
# ✍️ Task 5: your code here
# Hint: clean[["math_score", "science_score"]].agg([...])

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
clean[["math_score", "science_score"]].agg(["mean", "median", "min", "max"]).round(1)
```

**What this tells us:** The average student scores about 65 in both subjects. But the lowest scores are near 20 (maths) and 11 (science), so some students are struggling a lot even though the average looks fine.

</details>

## Task 6 — Group comparisons ⭐⭐⭐

Answer **questions 2 and 3**:

1. Average maths and science score by `school_type`.
2. Average maths and science score by `extra_tuition`.
3. Bonus: average maths score by `district`, highest first.


```python
# ✍️ Task 6: your code here
# Hint: clean.groupby("...")[["math_score", "science_score"]].mean().round(1)

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
print(clean.groupby("school_type")[["math_score", "science_score"]].mean().round(1), "\n")
print(clean.groupby("extra_tuition")[["math_score", "science_score"]].mean().round(1), "\n")
print(clean.groupby("district")["math_score"].mean().round(1).sort_values(ascending=False))
```

**What this tells us:** Institutional schools are only about 1–2 points ahead of community schools, a small gap. Students with extra tuition score about **7 points higher** in both subjects, a much bigger gap. Kathmandu is slightly ahead of the other districts.

</details>

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Correlation is not causation</p>

Tuition students score higher, but that does not *prove* tuition causes it. Families who pay for tuition may also have more time, books or a quieter home to study. Use careful words: *"is associated with"*, not *"causes"*.

</div>

## Task 7 — Create new columns ⭐⭐⭐

Answer **question 4**:

1. Add a column `math_result` that says `"Pass"` if `math_score` is 40 or more, otherwise `"Fail"`. How many fail?
2. Add a column `math_band` with bands: below 40, 40–59, 60–79, 80+.
3. Bonus: do failing students study fewer hours? Compare the average `study_hours_per_day` and `attendance_pct` for Pass vs Fail.


```python
# ✍️ Task 7: your code here
# Hint 1: np.where(condition, "Pass", "Fail")
# Hint 2: pd.cut(column, bins=[0, 40, 60, 80, 101], labels=[...], right=False)

```

<details markdown="1">
<summary>👀 Show solution</summary>

```py
clean["math_result"] = np.where(clean["math_score"] >= 40, "Pass", "Fail")
print(clean["math_result"].value_counts(), "\n")

clean["math_band"] = pd.cut(clean["math_score"], bins=[0, 40, 60, 80, 101],
                            labels=["Below 40", "40-59", "60-79", "80+"], right=False)
print(clean["math_band"].value_counts().sort_index(), "\n")

print(clean.groupby("math_result")[["study_hours_per_day", "attendance_pct"]].mean().round(1))
```

`right=False` means each band includes its left edge: a score of exactly 40 goes in "40-59", not "Below 40". The last edge is 101 so that a perfect 100 is included.

**What this tells us:** About 16 students (5%) fail maths. Failing students study much less at home and attend less on average. These are the students the support classes should target.

</details>

## Task 8 — Write 3 insights for the education office ⭐⭐⭐

Write **three insights** in a Markdown cell. Each insight should have:

- a **finding** with a number,
- what it **means** for the office,
- a possible **action**.

<details markdown="1">
<summary>👀 Show example insights</summary>

1. **Extra tuition is associated with about 7 more marks** in both maths and science (≈ 69 vs 62). *Meaning:* extra help seems to matter. *Action:* offer free after-school support classes in community schools for students who cannot pay for tuition.
2. **About 5% of students (16) fail maths**, and they study less at home and attend school less. *Meaning:* failing is linked to habits we can influence. *Action:* track attendance monthly and contact families early when it drops.
3. **The gap between community and institutional schools is small (about 2 marks).** *Meaning:* school type alone does not decide results. *Action:* focus support on study habits and attendance rather than school type.

*Limitation:* this is one year of synthetic data and shows associations, not causes.

</details>

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Good insight vs weak insight</p>

**Weak:** "Tuition students have higher scores." (No number, no meaning, no action.)

**Good:** "Students with extra tuition score about 7 marks higher in maths (69 vs 62), which suggests extra help matters. The office could pilot free support classes in community schools."

</div>

## ✅ Self-check rubric

Score yourself honestly before you finish (✅ = done, 🟡 = partly, ❌ = not yet).

| Skill | ✅ I can... |
|---|---|
| Load | ...load a CSV and show its shape and first rows |
| Inspect | ...use `info()` / `describe()` and explain types, ranges and missing values |
| Find dirt | ...count missing values and duplicates, and check text consistency |
| Clean | ...remove duplicates and handle missing values **with a written reason** |
| Summarise | ...calculate mean, median, min and max for several columns |
| Group | ...compare groups with `groupby` and explain the difference |
| Derive | ...create new columns with `np.where` and `pd.cut` |
| Interpret | ...write insights with a number, a meaning and an action |

## 🎲 Class activity: "Insight auction"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. Each pair writes their **best insight** on a sheet of paper (number + meaning + action).
2. Every pair gets an imaginary budget of **NPR 10,000** "education office money".
3. Pairs read their insights aloud. Others **bid** on the insights they would fund as an education officer.
4. The highest-funded insights win. Discuss as a class: what made them convincing? (Usually: a clear number, a realistic action, and honesty about limits.)

</div>

## 🔁 Now do the same with your TEAM PROJECT dataset

The workflow you just followed works for **any** dataset. Use it as your team's recipe:

| Step | School lab | Your team project |
|---|---|---|
| 1. Load | `load_data("school_results.csv")` | `pd.read_csv("your_file.csv")` or upload to Colab first |
| 2. Inspect | `info()`, `describe()` | Same, plus write what each column means |
| 3. Find dirt | missing, duplicates, text | All 5 kinds of dirt (Session 1.3) |
| 4. Clean | drop duplicates, fill/drop | Write a `clean_...()` function and a cleaning log |
| 5. Summarise | mean, median, min, max | The key numbers behind your objectives |
| 6. Group | by school type, tuition | By the groups in your SMART objectives |
| 7. Derive | pass/fail, bands | Columns your question needs (month, region, category...) |
| 8. Insights | 3 insights | Findings + interpretation for your stakeholders |

To load your own file in Colab, use this (display-only here because the docs build cannot upload files):

```py
from google.colab import files
uploaded = files.upload()               # choose your CSV from your computer
team = pd.read_csv("your_file.csv")     # use the exact file name you uploaded
team.head()
```

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Keep a cleaning log</p>

Keep a small table in your notebook as you work: **Problem found → Rows affected → What we did → Why**. It becomes the "cleaning steps" section of your report almost for free.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Skipping the inspection** and going straight to averages. Duplicates and gaps silently change your answers.
- **Forgetting `.copy()`** and then wondering why the original data changed, or seeing a `SettingWithCopyWarning`.
- **Comparing groups of very different sizes** without saying so. Always show the counts too (`.agg(["count", "mean"])`).
- **Writing "tuition causes higher marks".** Say "is associated with".
- **Code without words.** Every result needs a sentence starting with "What this tells us:".

</div>

## ✅ Quick quiz

**1.** The office said 300 students, but the file had 306 rows. What should you suspect first?

<details markdown="1">
<summary>👀 Answer</summary>

**Duplicates.** Check with `school.duplicated().sum()`. Here there were exactly 6.

</details>

**2.** Why might you fill missing attendance with the median but drop missing science scores?

<details markdown="1">
<summary>👀 Answer</summary>

Attendance is a background factor, and the median is a fair typical value. Science score is an outcome we report and compare, so a guessed score would distort the results.

</details>

**3.** What does `right=False` do in `pd.cut(..., bins=[0, 40, 60, 80, 101], right=False)`?

<details markdown="1">
<summary>👀 Answer</summary>

Each band includes its **left** edge and excludes its right edge, so 40 goes into "40-59". The last edge is 101 so that 100 is included in "80+".

</details>

## 📝 Assignment connection: Team Project "Analyzing the Data"

Apply this lab's workflow to your **team project dataset** and write a **1–2 page report**. Use this checklist, which follows the rubric:

- [ ] **Import & understanding:** load the data, describe its source, size and columns. *(10%)*
- [ ] **Cleaning:** every problem found, what you did and why (your cleaning log). *(20%)*
- [ ] **Analysis:** summary statistics and group comparisons linked to your objectives. *(25%)*
- [ ] **Findings:** 3–5 clear findings, each with a number. *(20%)*
- [ ] **Interpretation:** what the findings mean for your stakeholders, plus limitations. *(15%)*
- [ ] **Report quality:** headings for dataset description, cleaning steps, key findings, interpretation. *(5%)*
- [ ] **Accountability:** every member contributes; note any AI tools used and how. *(5%)*

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Report skeleton (1–2 pages)</p>

1. **Dataset description:** source + link, rows × columns, years, key columns.
2. **Cleaning steps:** the cleaning log table, plus a before/after line.
3. **Key findings:** 3–5 bullet points with numbers (a small table helps).
4. **Interpretation:** what it means, recommended actions, limitations, next steps.

</div>

## 📚 Go further

- *Data Preparation for Machine Learning* (Jason Brownlee): the selected chapters on data cleaning.
- Course Reader: **Modules 01–03 & 07 practice file** (pp. 350–391).
- [Pandas: Group by (split-apply-combine)](https://pandas.pydata.org/docs/user_guide/groupby.html).
- [pandas.cut documentation](https://pandas.pydata.org/docs/reference/api/pandas.cut.html) for making bands.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Unseen dataset | Data you have not worked with before |
| Checkpoint | A known-good point to restart from |
| `np.where` | "If this, then A, otherwise B" for a whole column |
| `pd.cut` | Puts numbers into bands (bins), like grade ranges |
| Insight | A finding + what it means + what to do |
| Association | Two things that move together, without proof that one causes the other |
| Cleaning log | A table of the problems found and how you fixed them |
