# Session 2.5 — Lab: Choosing & Justifying Charts

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/10_viz_lab.ipynb)

**Big idea:** A chart is an answer to a question. In this lab you get a dataset you have never seen, choose the right chart for each business question, build it cleanly, and explain **why** you chose it.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this lab you can:

- Independently produce a **clean, well-labelled set of charts** from an unseen dataset.
- **Justify each chart choice** against the communication goal, using the "Question → Chart type → Why → Takeaway" template.
- **Spot and fix** common chart mistakes (truncated axes, clutter, missing labels).

</div>

🧭 **Where we are:** Sessions 2.1–2.4 gave you EDA, Matplotlib, Seaborn and storytelling. This lab puts them together on new data, with less hand-holding. Module 3 next starts machine learning.

## ▶️ Setup

Run the cell below first (click it and press **Shift + Enter**).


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

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter
sns.set_theme(style="whitegrid", palette="colorblind")
print("Ready!")
```

    Ready!


## 🗺️ Mission briefing

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍷 Your client: the Chitlang wine & cheese shop</p>

Didi runs a small shop beside the road to Kulekhani. She sells **Kiwi Wine**, **Apple Wine**, **Local Cheese** and **Strawberry Jam** to tourists, online customers and nearby hotels.

Every year before **Dashain**, she has the same headache. If she orders too little, shelves are empty while Kathmandu tourists crowd the shop. If she orders too much, cheese spoils and money is stuck in stock.

She hands you two years of monthly sales and says: *"Show me, in a few clear charts, what to stock up on for Dashain and when to order it."*

Your mission: **3 charts** (1 Matplotlib + 2 Seaborn), each with a written rationale.

</div>


```python
wine = load_data("chitlang_wine_sales.csv")
wine.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>month</th>
      <th>product</th>
      <th>units_sold</th>
      <th>unit_price_npr</th>
      <th>revenue_npr</th>
      <th>main_channel</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2024-01</td>
      <td>Kiwi Wine</td>
      <td>308</td>
      <td>1200</td>
      <td>369600</td>
      <td>Shop</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2024-02</td>
      <td>Kiwi Wine</td>
      <td>309</td>
      <td>1200</td>
      <td>370800</td>
      <td>Hotel Supply</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2024-03</td>
      <td>Kiwi Wine</td>
      <td>350</td>
      <td>1200</td>
      <td>420000</td>
      <td>Shop</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2024-04</td>
      <td>Kiwi Wine</td>
      <td>366</td>
      <td>1200</td>
      <td>439200</td>
      <td>Shop</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2024-05</td>
      <td>Kiwi Wine</td>
      <td>333</td>
      <td>1200</td>
      <td>399600</td>
      <td>Online</td>
    </tr>
  </tbody>
</table>
</div>



## Step 1: Quick profiling (5 minutes)

Always do the "health check-up" from Session 2.1 first.


```python
print("Shape:", wine.shape)
wine.info()
```

    Shape: (96, 6)
    <class 'pandas.DataFrame'>
    RangeIndex: 96 entries, 0 to 95
    Data columns (total 6 columns):
     #   Column          Non-Null Count  Dtype
    ---  ------          --------------  -----
     0   month           96 non-null     str  
     1   product         96 non-null     str  
     2   units_sold      96 non-null     int64
     3   unit_price_npr  96 non-null     int64
     4   revenue_npr     96 non-null     int64
     5   main_channel    96 non-null     str  
    dtypes: int64(3), str(3)
    memory usage: 4.6 KB



```python
# What is in each text column?
print(wine["product"].unique())
print(wine["main_channel"].unique())
print("Months from", wine["month"].min(), "to", wine["month"].max())
```

    <StringArray>
    ['Kiwi Wine', 'Apple Wine', 'Local Cheese', 'Strawberry Jam']
    Length: 4, dtype: str
    <StringArray>
    ['Shop', 'Hotel Supply', 'Online']
    Length: 3, dtype: str
    Months from 2024-01 to 2025-12



```python
# Turn the text month "2024-01" into a real date, and add helpful features
wine["date"] = pd.to_datetime(wine["month"])
wine["year"] = wine["date"].dt.year.astype(str)       # as text, so Seaborn treats it as a category
wine["month_num"] = wine["date"].dt.month
wine["is_festival_season"] = wine["month_num"].isin([10, 11, 12])   # Dashain, Tihar and the winter holidays
wine.describe().round(0)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>units_sold</th>
      <th>unit_price_npr</th>
      <th>revenue_npr</th>
      <th>date</th>
      <th>month_num</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>96.0</td>
      <td>96.0</td>
      <td>96.0</td>
      <td>96</td>
      <td>96.0</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>362.0</td>
      <td>800.0</td>
      <td>288674.0</td>
      <td>2024-12-15 22:00:00</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>min</th>
      <td>209.0</td>
      <td>350.0</td>
      <td>73150.0</td>
      <td>2024-01-01 00:00:00</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>277.0</td>
      <td>575.0</td>
      <td>183188.0</td>
      <td>2024-06-23 12:00:00</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>330.0</td>
      <td>825.0</td>
      <td>286325.0</td>
      <td>2024-12-16 12:00:00</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>424.0</td>
      <td>1050.0</td>
      <td>379250.0</td>
      <td>2025-06-08 12:00:00</td>
      <td>9.0</td>
    </tr>
    <tr>
      <th>max</th>
      <td>759.0</td>
      <td>1200.0</td>
      <td>654000.0</td>
      <td>2025-12-01 00:00:00</td>
      <td>12.0</td>
    </tr>
    <tr>
      <th>std</th>
      <td>118.0</td>
      <td>328.0</td>
      <td>142090.0</td>
      <td>NaN</td>
      <td>3.0</td>
    </tr>
  </tbody>
</table>
</div>



**Profile notes:** 96 rows = 4 products × 24 months (Jan 2024 to Dec 2025). No missing values. Each row is one product in one month: already **tidy**, so Seaborn will be happy.

## Step 2: The chart choice game 🎮

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Chart choice game (10 minutes, in pairs)</p>

For each of Didi's questions, pick a chart type **before** opening the answer. Score 1 point per correct choice and 1 bonus point for a good "why". Remember the table from Session 2.2: compare → bar, trend → line, distribution → histogram/box, relationship → scatter, part of whole → stacked bar.

</div>

**Q1.** "How have my total sales changed month by month over the two years?"

<details markdown="1">
<summary>👀 Show answer</summary>

**Line chart.** It is a **trend over time**; lines show rises and falls across months naturally.

</details>

**Q2.** "Which product earns me the most money?"

<details markdown="1">
<summary>👀 Show answer</summary>

**Sorted (horizontal) bar chart.** It **compares categories**; sorted bars show the ranking instantly.

</details>

**Q3.** "In which months does each product sell most? I want to see all four products and all twelve months at once."

<details markdown="1">
<summary>👀 Show answer</summary>

**Heatmap** (product × month). Two categories plus one number; colour intensity shows the busy months at a glance.

</details>

**Q4.** "How much do my monthly cheese sales usually vary? What's a normal month versus an unusual one?"

<details markdown="1">
<summary>👀 Show answer</summary>

**Boxplot or histogram.** This is a **distribution** question; a boxplot also shows unusual months as dots.

</details>

**Q5.** "What share of each month's revenue comes from each product?"

<details markdown="1">
<summary>👀 Show answer</summary>

**Stacked bar chart** (one bar per month, split by product), a **part of a whole** that also changes over time. Not 24 pie charts!

</details>

## Step 3: Task 1 — a Matplotlib trend chart

**Question:** When do total sales rise, and how early should Didi prepare?


```python
# Total units sold per month (all four products added together)
monthly_units = wine.groupby("date")["units_sold"].sum()
monthly_units.head()
```




    date
    2024-01-01    1258
    2024-02-01    1238
    2024-03-01    1392
    2024-04-01    1444
    2024-05-01    1231
    Name: units_sold, dtype: int64




```python
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(monthly_units.index, monthly_units.values, marker="o", color="#0173b2", linewidth=2)

# Shade the festival season (October to December) in each year
for year in [2024, 2025]:
    ax.axvspan(pd.Timestamp(f"{year}-09-15"), pd.Timestamp(f"{year}-12-15"), color="#de8f05", alpha=0.15)
ax.text(pd.Timestamp("2024-09-20"), 2200, "Dashain–Tihar season", color="#a05a00")

ax.set_title("Sales jump about 40% every October–December festival season")
ax.set_xlabel("Month")
ax.set_ylabel("Units sold per month (all products)")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.set_ylim(0, 2400)                                  # start at zero for honesty
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```


    
![png](10_viz_lab_files/10_viz_lab_13_0.png)
    


**Takeaway:** every year sales climb sharply in October and stay high until December, then dip in the monsoon. 2025 is a little higher than 2024 at every point, so the business is growing.

<div class="admonition tip" markdown="1">
<p class="admonition-title">📝 Rationale (Question → Chart type → Why → Takeaway)</p>

- **Question:** When do total sales rise, and how early should Didi prepare?
- **Chart type:** Line chart (Matplotlib), with the festival months shaded.
- **Why:** It is a trend over 24 months; a line shows the rhythm of the seasons, and shading points the eye to the festival period.
- **Takeaway:** Sales rise about 40% from October to December every year. Stock must be ordered by **September**.

</div>

## Step 4: Task 2 — a Seaborn comparison chart

**Question:** Which products earn the most, and are they growing?


```python
fig, ax = plt.subplots(figsize=(9, 5))
order = wine.groupby("product")["revenue_npr"].sum().sort_values(ascending=False).index
sns.barplot(data=wine, y="product", x="revenue_npr", hue="year", order=order,
            estimator="sum", errorbar=None, ax=ax)

ax.set_title("Kiwi Wine is the top earner, and every product grew in 2025")
ax.set_xlabel("Total revenue for the year (NPR)")
ax.set_ylabel("Product")
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.legend(title="Year")
plt.show()
```


    
![png](10_viz_lab_files/10_viz_lab_16_0.png)
    


**Takeaway:** Kiwi Wine brings in the most money, followed by Local Cheese. All four products sold more in 2025 than in 2024.

<div class="admonition tip" markdown="1">
<p class="admonition-title">📝 Rationale</p>

- **Question:** Which products earn the most, and are they growing?
- **Chart type:** Grouped horizontal bar chart (Seaborn `barplot` with `hue="year"`).
- **Why:** Comparing categories → bars. Sorted so the ranking is obvious; `hue` adds the year-on-year comparison without a second chart. `errorbar=None` because these are totals, not averages.
- **Takeaway:** Kiwi Wine is the priority product for Dashain stock, since running out of it costs the most.

</div>

## Step 5: Task 3 — a Seaborn statistical chart

**Question:** In which months does each product sell most?


```python
# Average units per product for each calendar month (averaging 2024 and 2025)
table = wine.pivot_table(index="product", columns="month_num", values="units_sold", aggfunc="mean").round(0)
table.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
table
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Jan</th>
      <th>Feb</th>
      <th>Mar</th>
      <th>Apr</th>
      <th>May</th>
      <th>Jun</th>
      <th>Jul</th>
      <th>Aug</th>
      <th>Sep</th>
      <th>Oct</th>
      <th>Nov</th>
      <th>Dec</th>
    </tr>
    <tr>
      <th>product</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Apple Wine</th>
      <td>244.0</td>
      <td>244.0</td>
      <td>280.0</td>
      <td>270.0</td>
      <td>252.0</td>
      <td>238.0</td>
      <td>230.0</td>
      <td>218.0</td>
      <td>230.0</td>
      <td>354.0</td>
      <td>353.0</td>
      <td>380.0</td>
    </tr>
    <tr>
      <th>Kiwi Wine</th>
      <td>332.0</td>
      <td>324.0</td>
      <td>382.0</td>
      <td>393.0</td>
      <td>362.0</td>
      <td>296.0</td>
      <td>300.0</td>
      <td>294.0</td>
      <td>354.0</td>
      <td>516.0</td>
      <td>478.0</td>
      <td>504.0</td>
    </tr>
    <tr>
      <th>Local Cheese</th>
      <td>453.0</td>
      <td>451.0</td>
      <td>540.0</td>
      <td>536.0</td>
      <td>431.0</td>
      <td>370.0</td>
      <td>358.0</td>
      <td>386.0</td>
      <td>446.0</td>
      <td>600.0</td>
      <td>670.0</td>
      <td>664.0</td>
    </tr>
    <tr>
      <th>Strawberry Jam</th>
      <td>272.0</td>
      <td>282.0</td>
      <td>310.0</td>
      <td>296.0</td>
      <td>278.0</td>
      <td>218.0</td>
      <td>266.0</td>
      <td>252.0</td>
      <td>273.0</td>
      <td>386.0</td>
      <td>417.0</td>
      <td>417.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
fig, ax = plt.subplots(figsize=(11, 4.5))
sns.heatmap(table, annot=True, fmt=".0f", cmap="YlOrBr", linewidths=0.5,
            cbar_kws={"label": "Average units sold per month"}, ax=ax)
ax.set_title("Every product peaks in Oct–Dec; Local Cheese and Kiwi Wine sell the most units")
ax.set_xlabel("Month (average of 2024 and 2025)")
ax.set_ylabel("Product")
plt.show()
```


    
![png](10_viz_lab_files/10_viz_lab_20_0.png)
    


**Takeaway:** the Oct–Dec columns are the darkest for every product, a smaller bump appears in March–April (spring tourists), and June–August is pale (monsoon).

<div class="admonition tip" markdown="1">
<p class="admonition-title">📝 Rationale</p>

- **Question:** In which months does each product sell most?
- **Chart type:** Annotated heatmap (Seaborn `heatmap`), products × months.
- **Why:** 4 products × 12 months = 48 numbers. A table of numbers is hard to scan; colour makes the busy months jump out, and `annot=True` keeps the exact values.
- **Takeaway:** Order extra cheese and kiwi wine for October–December; order **less** cheese for the monsoon, because it spoils.

</div>

### ✍️ Your turn: a fourth chart

Didi asks: *"How much do my monthly sales of each product usually vary?"* Make a Seaborn **boxplot** of `units_sold` by `product`, fully formatted, and write the 4-line rationale in a Markdown cell.


```python
# ✍️ Write your code below

```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=wine, x="product", y="units_sold", hue="product", legend=False, ax=ax)
ax.set_title("Local Cheese sells the most units, and varies the most from month to month")
ax.set_xlabel("Product")
ax.set_ylabel("Units sold per month")
plt.show()
```

- **Question:** How much do monthly sales vary for each product?
- **Chart type:** Boxplot.
- **Why:** A distribution question across 4 groups; boxes show the typical range and the whiskers show the extremes (the festival months).
- **Takeaway:** Cheese has the widest box, so its stock is the hardest to plan. Order it in smaller batches more often.

</details>

## Step 6: "Spot what's wrong" gallery 🔍

Each chart below has a deliberate problem. Look carefully, write down what is wrong, then open the answer.

### Bad chart A


```python
product_rev = wine.groupby("product")["revenue_npr"].sum().sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(product_rev.index, product_rev.values, color="#0173b2")
ax.set_ylim(2_400_000, 11_500_000)
ax.set_title("Revenue by product, 2024–2025")
ax.set_ylabel("Revenue (NPR)")
plt.show()
```


    
![png](10_viz_lab_files/10_viz_lab_25_0.png)
    


<details markdown="1">
<summary>👀 What's wrong?</summary>

The **y-axis is truncated**: it starts at NPR 24 lakh, not zero. Strawberry Jam's bar almost disappears and Kiwi Wine looks dozens of times bigger, although in reality Kiwi Wine earns about 4 times as much as jam. Bar lengths lie. **Fix:** `ax.set_ylim(0, ...)` or simply remove the `set_ylim` line.

</details>

### Bad chart B


```python
fig, ax = plt.subplots(figsize=(9, 5))
for (product, channel), group in wine.groupby(["product", "main_channel"]):
    ax.plot(group["date"], group["units_sold"], marker="*", linewidth=3, label=f"{product} / {channel}")
ax.grid(True, color="black")
ax.legend(fontsize=7, ncol=2)
ax.set_title("Sales")
plt.show()
```


    
![png](10_viz_lab_files/10_viz_lab_27_0.png)
    


<details markdown="1">
<summary>👀 What's wrong?</summary>

**Too many colours and too much clutter.** Twelve product/channel lines, star markers, thick lines and a black grid make a "spaghetti chart" where nothing can be read. Also, splitting by channel breaks each line into jumpy pieces. The title "Sales" says nothing, and there are no axis labels. **Fix:** one line per product (4 lines), a light grid, thin lines, a finding title and labels, or a heatmap as in Task 3.

</details>

### Bad chart C


```python
cheese = wine[wine["product"] == "Local Cheese"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(cheese["date"], cheese["units_sold"])
plt.show()
```


    
![png](10_viz_lab_files/10_viz_lab_29_0.png)
    


<details markdown="1">
<summary>👀 What's wrong?</summary>

**Missing labels.** No title, no axis labels, no units. Is this cheese, wine or jam? Units, kilograms or rupees? A chart without labels is a riddle. **Fix:** a finding title ("Cheese sales peak every October–December"), `ax.set_xlabel("Month")`, `ax.set_ylabel("Units of cheese sold per month")`.

</details>

### ✍️ Your turn: fix one

Pick one bad chart and remake it properly. Use the self-check list below.


```python
# ✍️ Write your fixed chart below

```

<details markdown="1">
<summary>👀 Show answer (Bad chart C, fixed)</summary>

```py
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(cheese["date"], cheese["units_sold"], marker="o", color="#029e73")
ax.set_title("Local Cheese sales peak every October–December")
ax.set_xlabel("Month")
ax.set_ylabel("Units of cheese sold per month")
ax.set_ylim(0, None)
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```

</details>

## ✅ Self-check checklist

Before you submit any chart, tick every box:

- [ ] The chart answers **one clear question**.
- [ ] The **chart type** matches the question (compare / trend / distribution / relationship / part-of-whole).
- [ ] The **title states the finding**, not just the topic.
- [ ] **Both axes are labelled, with units** (NPR, units, months, °C).
- [ ] Large numbers have **thousands separators** (1,200,000 not 1200000 or 1.2e6).
- [ ] **Bars start at zero.**
- [ ] **Colour is used with purpose** (one highlight or a meaningful `hue`, colour-blind-friendly palette).
- [ ] **No clutter:** light grid, no 3D, no unnecessary legend, no overlapping labels.
- [ ] A **one-line takeaway** appears in Markdown under the chart.
- [ ] A **rationale** (Question → Chart type → Why → Takeaway) is written.

## 🎲 Class activity: "Gallery and shark tank"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. Each pair displays its best chart from today on screen (or prints it).
2. Another pair has 2 minutes to "attack" it using the self-check checklist, and finds as many problems as possible.
3. The owners have 1 minute to defend their **chart choice** with their rationale.
4. The class votes: "Would Didi understand this chart in 5 seconds?" 👍 / 👎

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Choosing the chart before the question.** Write the question first.
- **Using `barplot` for totals without `estimator="sum"`.** By default Seaborn shows the **average**, not the total.
- **Forgetting that "2024-01" is text.** Convert with `pd.to_datetime` for a proper time axis.
- **Rationales that only describe** ("this is a bar chart"). Explain **why** it suits the question.
- **Copy-pasting the same chart type three times.** The assignment rewards variety.

</div>

## ✅ Quick quiz

**1.** Didi wants to compare the four products' total revenue. Which chart, and should the axis start at zero?

<details markdown="1">
<summary>👀 Answer</summary>

A **sorted bar chart**, and **yes**, bars must start at zero so that their lengths are honest.

</details>

**2.** What does `estimator="sum"` change in `sns.barplot`?

<details markdown="1">
<summary>👀 Answer</summary>

The bar shows the **total** of each group instead of the default **average**.

</details>

**3.** Name the four parts of a chart rationale.

<details markdown="1">
<summary>👀 Answer</summary>

**Question → Chart type → Why → Takeaway.**

</details>

**4.** When is a heatmap a better choice than a line chart for monthly data?

<details markdown="1">
<summary>👀 Answer</summary>

When you need to compare **many groups across many periods** at once (e.g. 4 products × 12 months) and a line chart would become a spaghetti of overlapping lines.

</details>

## 📝 Assignment connection: Creating a Project Chart (5%)

Using a **new dataset** (not the course datasets), produce **3 charts: 1 Matplotlib and 2 Seaborn**, each fully formatted, with a **rationale per chart**. Use this checklist, which follows the rubric:

- [ ] **Dataset:** a new, suitable dataset, loaded and briefly profiled (source, rows, columns, missing values). *(15%)*
- [ ] **Matplotlib chart:** built with `fig, ax`, with a title, labels, units and formatting. *(15%)*
- [ ] **Seaborn charts (2):** different types (e.g. a bar with `hue` and a heatmap or boxplot). *(20%)*
- [ ] **Formatting:** finding titles, axis labels with units, thousands separators, zero baselines, readable legends. *(15%)*
- [ ] **Selection and rationale:** Question → Chart type → Why → Takeaway for each chart. *(15%)*
- [ ] **Code quality:** short commented cells, runs top to bottom without errors. *(10%)*
- [ ] **Notebook organisation:** headings, a mission/question at the top, takeaways under every chart. *(10%)*

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Where to find a new dataset</p>

- [Open Data Nepal](https://opendatanepal.com/) and the [Nepal Rastra Bank](https://www.nrb.org.np/) statistics pages.
- [Kaggle Datasets](https://www.kaggle.com/datasets) (search for "Nepal", "tourism", "retail").
- [Our World in Data](https://ourworldindata.org/) (download any chart's data as CSV).

</div>

## 📚 Go further

- Course Reader: **Modules 04–05 practice files** (pp. 371–400).
- [From Data to Viz](https://www.data-to-viz.com/): a decision tree for chart choice, with a "caveats" page for each chart.
- [The Data Visualisation Catalogue](https://datavizcatalogue.com/): what each chart type is good (and bad) for.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Unseen dataset | Data you have never worked with before |
| Rationale | A short written reason for a choice |
| Truncated axis | An axis that does not start at zero, which can exaggerate differences |
| Spaghetti chart | A line chart with so many lines that nothing can be read |
| axvspan | A Matplotlib command that shades a vertical band (e.g. a festival period) |
| estimator | In Seaborn, the calculation for each bar (mean by default, or sum) |
| pivot_table | Reshape data into a grid of rows × columns with a summary in each cell |
