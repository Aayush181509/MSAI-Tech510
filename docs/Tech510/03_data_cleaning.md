# Session 1.3 — Data Cleaning & Pre-processing Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/03_data_cleaning.ipynb)

**Big idea:** Real data is always a bit dirty. Before you analyse anything, you wash it: fix the types, remove duplicates, standardise the spelling and decide what to do with gaps. Clean data in, trustworthy answers out.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- **Detect and handle** missing values, duplicates and wrong data types.
- **Apply Pandas operations** to reshape, merge and group a dataset.
- **Produce a clean, analysis-ready dataset** from a raw source with a repeatable pipeline function.

</div>

🧭 **Where we are:** Last session you loaded a *clean* invoice dataset and asked it questions. Today you get the **messy** version, which is what real data looks like, and you clean it step by step. Next session we learn CRISP-DM and start the team project.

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


## 1. Why clean data at all?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: washing vegetables before cooking</p>

You bring saag, potatoes and tomatoes home from the haat bazaar. Before cooking you **wash off the mud**, **throw away the rotten ones**, **remove the stones** mixed in with the rice, and **cut everything to the same size**. Nobody skips this step, because dirty vegetables spoil the whole dish.

Data is the same. If you analyse dirty data, your totals, averages and charts will be wrong, and so will the decisions based on them. Analysts often say **"garbage in, garbage out"**. In real projects, cleaning takes **60–80% of the time**.

</div>

### The 5 kinds of dirty data

| # | Kind of dirt | Vegetable version | Data example |
|---|---|---|---|
| 1 | **Missing values** | An empty spot in the basket | An invoice with no amount |
| 2 | **Duplicates** | The same potato counted twice | The same invoice entered twice |
| 3 | **Wrong types** | Rice stored in the oil bottle | Amount `"Rs. 1,200"` stored as **text**, so Python can't add it |
| 4 | **Inconsistent text** | "aloo", "Aalu", "potato" for one thing | `KTM`, `kathmandu`, `" Kathmandu "` for one city |
| 5 | **Invalid or outlier values** | A stone in the dal | A negative bill, or a date in the year 2099 |

## 2. Load the messy data and look at it

Our dataset `wallet_invoices_messy.csv` is the same kind of eSewa/Khalti bill payments as last session, but collected from several branches that each typed things their own way.


```python
raw = load_data("wallet_invoices_messy.csv")
print("Shape (rows, columns):", raw.shape)
raw.head(8)
```

    Shape (rows, columns): (425, 8)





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
      <th>invoice_id</th>
      <th>date</th>
      <th>customer</th>
      <th>city</th>
      <th>category</th>
      <th>payment_method</th>
      <th>amount_npr</th>
      <th>status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1178</td>
      <td>2025-04-03</td>
      <td>Rita Tamang</td>
      <td>Lalitpur</td>
      <td>Electricity Bill</td>
      <td>Bank Transfer</td>
      <td>Rs. 3,840</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1094</td>
      <td>2025-06-10</td>
      <td>Gita Maharjan</td>
      <td>Kathmandu</td>
      <td>Electricity Bill</td>
      <td>Khalti</td>
      <td>2560.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1360</td>
      <td>2025-06-16</td>
      <td>Suman Pokharel</td>
      <td>Bhaktapur</td>
      <td>Hotel Booking</td>
      <td>Bank Transfer</td>
      <td>11920.0</td>
      <td>Pending</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1283</td>
      <td>18/04/2025</td>
      <td>Hari Sharma</td>
      <td>Biratnagar</td>
      <td>Tuition Fee</td>
      <td>Bank Transfer</td>
      <td>NaN</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1548</td>
      <td>03/04/2025</td>
      <td>Sunita Pokharel</td>
      <td>Pokhara</td>
      <td>Mobile Recharge</td>
      <td>Bank Transfer</td>
      <td>490.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>5</th>
      <td>INV-1220</td>
      <td>Sep 11 2025</td>
      <td>Hari Pokharel</td>
      <td>Biratnagar</td>
      <td>Hotel Booking</td>
      <td>Bank Transfer</td>
      <td>14850.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>6</th>
      <td>INV-1507</td>
      <td>Jun 01 2025</td>
      <td>Kabita Adhikari</td>
      <td>Chitlang</td>
      <td>Mobile Recharge</td>
      <td>eSewa</td>
      <td>610.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>7</th>
      <td>INV-1399</td>
      <td>2025-02-13</td>
      <td>Srijana Shrestha</td>
      <td>Hetauda</td>
      <td>Mobile Recharge</td>
      <td>eSewa</td>
      <td>400.0</td>
      <td>Paid</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

Look at the `date` and `amount_npr` columns above. How many different date styles can you spot? What type do you think Pandas gave the `amount_npr` column: number or text?

</div>


```python
raw.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 425 entries, 0 to 424
    Data columns (total 8 columns):
     #   Column          Non-Null Count  Dtype
    ---  ------          --------------  -----
     0   invoice_id      425 non-null    str  
     1   date            425 non-null    str  
     2   customer        425 non-null    str  
     3   city            425 non-null    str  
     4   category        425 non-null    str  
     5   payment_method  409 non-null    str  
     6   amount_npr      394 non-null    str  
     7   status          425 non-null    str  
    dtypes: str(8)
    memory usage: 26.7 KB


The `amount_npr` column is stored as **text** (`str`, or `object` in older Pandas), not as a number. One `"Rs. 3,840"` is enough to make the whole column text. Let's see why that hurts:


```python
# "Adding" the first three amounts
first_three = raw["amount_npr"].head(3)
print(first_three.tolist())
print("Sum:", first_three.sum())
```

    ['Rs. 3,840', '2560.0', '11920.0']
    Sum: Rs. 3,8402560.011920.0


Python did not add the amounts; it **glued the text together** like beads on a string! And asking for an average fails completely:


```python
try:
    print(raw["amount_npr"].mean())
except TypeError as error:
    print("TypeError:", str(error)[:80])
    print("👉 Text cannot be averaged like numbers. We must convert this column first.")
```

    TypeError: Cannot perform reduction 'mean' with string dtype
    👉 Text cannot be averaged like numbers. We must convert this column first.


<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Golden rule</p>

**Never overwrite the raw data.** Keep `raw` untouched and do all cleaning on a copy called `df`. If you make a mistake, you can always start again from `raw`.

</div>


```python
df = raw.copy()
```

## 3. Find the dirt (detective step)

Before fixing anything, **measure** the problems. This becomes your "before" report.


```python
# Dirt 1: missing values per column
df.isna().sum()
```




    invoice_id         0
    date               0
    customer           0
    city               0
    category           0
    payment_method    16
    amount_npr        31
    status             0
    dtype: int64




```python
# Dirt 2: fully duplicated rows (every column identical to an earlier row)
print("Duplicate rows:", df.duplicated().sum())
```

    Duplicate rows: 25



```python
# Dirt 4: inconsistent text. value_counts() shows every spelling
df["city"].value_counts()
```




    city
    Kathmandu      109
    Pokhara         58
    Lalitpur        51
    Biratnagar      45
    Bhaktapur       41
    Chitlang        41
    Hetauda         34
    KTM              9
    pokhara          9
    Pokhara          9
     Kathmandu       6
    lalitpur         6
    Patan            4
    kathmandu        3
    Name: count, dtype: int64




```python
df["status"].value_counts()
```




    status
    Paid       303
    Late        56
    Pending     52
    late         5
    PAID         5
    paid         4
    Name: count, dtype: int64




```python
# Dirt 3 and 4: a sample of the different date styles
df["date"].sample(8, random_state=42).tolist()
```




    ['2025-06-25',
     '22/10/2025',
     '2025-10-01',
     'Jul 12 2025',
     '30/08/2025',
     '2025-02-16',
     '2025-05-24',
     '2025-07-01']



### ✍️ Your turn

Check the `category` and `payment_method` columns with `value_counts()`. Are there spelling problems? Use `value_counts(dropna=False)` to also count the missing values.


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
print(df["category"].value_counts())
print(df["payment_method"].value_counts(dropna=False))
```

The categories are spelled consistently. `payment_method` has clean spellings but some `NaN` (missing) values.

</details>

## 4. Step 1: Remove duplicates

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

A sahakari cashier accidentally enters the same deposit slip twice. At the end of the day the cash book shows more money than the drawer. Duplicates make totals **too big**.

</div>


```python
# Look at a few duplicates before deleting (always look first!)
df[df.duplicated(keep=False)].sort_values("invoice_id").head(6)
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
      <th>invoice_id</th>
      <th>date</th>
      <th>customer</th>
      <th>city</th>
      <th>category</th>
      <th>payment_method</th>
      <th>amount_npr</th>
      <th>status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>317</th>
      <td>INV-1001</td>
      <td>17/06/2025</td>
      <td>Anjali Khadka</td>
      <td>Pokhara</td>
      <td>Internet Bill</td>
      <td>Bank Transfer</td>
      <td>1390.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>148</th>
      <td>INV-1001</td>
      <td>17/06/2025</td>
      <td>Anjali Khadka</td>
      <td>Pokhara</td>
      <td>Internet Bill</td>
      <td>Bank Transfer</td>
      <td>1390.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>196</th>
      <td>INV-1025</td>
      <td>2025-01-04</td>
      <td>Manisha Limbu</td>
      <td>Lalitpur</td>
      <td>Mobile Recharge</td>
      <td>Khalti</td>
      <td>830.0</td>
      <td>Pending</td>
    </tr>
    <tr>
      <th>227</th>
      <td>INV-1025</td>
      <td>2025-01-04</td>
      <td>Manisha Limbu</td>
      <td>Lalitpur</td>
      <td>Mobile Recharge</td>
      <td>Khalti</td>
      <td>830.0</td>
      <td>Pending</td>
    </tr>
    <tr>
      <th>73</th>
      <td>INV-1029</td>
      <td>2025-04-25</td>
      <td>Suman Pokharel</td>
      <td>Biratnagar</td>
      <td>Electricity Bill</td>
      <td>Khalti</td>
      <td>580.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>207</th>
      <td>INV-1029</td>
      <td>2025-04-25</td>
      <td>Suman Pokharel</td>
      <td>Biratnagar</td>
      <td>Electricity Bill</td>
      <td>Khalti</td>
      <td>580.0</td>
      <td>Late</td>
    </tr>
  </tbody>
</table>
</div>




```python
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows. Rows now: {len(df)}")
```

    Removed 25 duplicate rows. Rows now: 400



```python
# Extra check: is every invoice_id now unique?
print("Repeated invoice IDs:", df["invoice_id"].duplicated().sum())
```

    Repeated invoice IDs: 0


## 5. Step 2: Fix inconsistent text

Three tools do most of the work:

- `.str.strip()` removes extra spaces at the start and end (`" Kathmandu "` → `"Kathmandu"`).
- `.str.title()` makes Title Case (`"kathmandu"` → `"Kathmandu"`, `"PAID"` → `"Paid"`).
- `.replace({...})` maps nicknames to official names (`"Ktm"` → `"Kathmandu"`).


```python
df["city"] = df["city"].str.strip().str.title()
df["city"].value_counts()
```




    city
    Kathmandu     110
    Pokhara        70
    Lalitpur       55
    Biratnagar     43
    Bhaktapur      39
    Chitlang       39
    Hetauda        32
    Ktm             8
    Patan           4
    Name: count, dtype: int64



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

`"Ktm"` and `"Patan"` are still there. Patan is the old name of Lalitpur. What should the mapping dictionary look like?

</div>


```python
city_fix = {"Ktm": "Kathmandu", "Patan": "Lalitpur"}
df["city"] = df["city"].replace(city_fix)
df["city"].value_counts()
```




    city
    Kathmandu     118
    Pokhara        70
    Lalitpur       59
    Biratnagar     43
    Bhaktapur      39
    Chitlang       39
    Hetauda        32
    Name: count, dtype: int64




```python
# Same idea for status
df["status"] = df["status"].str.strip().str.title()
df["status"].value_counts()
```




    status
    Paid       293
    Late        58
    Pending     49
    Name: count, dtype: int64



## 6. Step 3: Fix wrong types (text amounts → numbers)

To turn `"Rs. 1,200"` into the number `1200` we remove the `"Rs."` and the comma, then convert.


```python
# Try it on a tiny example first
sample = pd.Series(["Rs. 1,200", "2560.0", None])
cleaned = sample.str.replace("Rs.", "", regex=False).str.replace(",", "", regex=False).str.strip()
pd.to_numeric(cleaned, errors="coerce")
```




    0    1200.0
    1    2560.0
    2       NaN
    dtype: float64



`errors="coerce"` means: *if something still cannot become a number, put `NaN` instead of crashing*. Now the real column:


```python
amount_text = (
    df["amount_npr"]
    .str.replace("Rs.", "", regex=False)   # remove the currency label
    .str.replace(",", "", regex=False)     # remove thousands commas
    .str.strip()                           # remove leftover spaces
)
df["amount_npr"] = pd.to_numeric(amount_text, errors="coerce")
print("Type now:", df["amount_npr"].dtype)
print("Missing amounts:", df["amount_npr"].isna().sum())
```

    Type now: float64
    Missing amounts: 30


The missing count should be the **same** as before conversion. If it went up, some text could not be converted and you should look at those rows.

## 7. Step 4: Standardise mixed dates (the honest truth)

The `date` column has three styles: `2025-04-03`, `18/04/2025` and `Sep 11 2025`. The quick answer you'll find online is:

```py
pd.to_datetime(df["date"], format="mixed", dayfirst=True)
```

`format="mixed"` tells Pandas to guess each row separately, and `dayfirst=True` says "in `05/01/2025`, the 05 is the day". Let's test it on four dates whose true answers we know.


```python
test = pd.Series(["2025-04-03", "18/04/2025", "05/01/2025", "Sep 11 2025"])
#   truth:         3 April       18 April      5 January     11 September
pd.DataFrame({
    "text": test,
    "mixed + dayfirst": pd.to_datetime(test, format="mixed", dayfirst=True).dt.strftime("%d %b %Y"),
    "mixed only":       pd.to_datetime(test, format="mixed").dt.strftime("%d %b %Y"),
})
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
      <th>text</th>
      <th>mixed + dayfirst</th>
      <th>mixed only</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-04-03</td>
      <td>04 Mar 2025</td>
      <td>03 Apr 2025</td>
    </tr>
    <tr>
      <th>1</th>
      <td>18/04/2025</td>
      <td>18 Apr 2025</td>
      <td>18 Apr 2025</td>
    </tr>
    <tr>
      <th>2</th>
      <td>05/01/2025</td>
      <td>05 Jan 2025</td>
      <td>01 May 2025</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sep 11 2025</td>
      <td>11 Sep 2025</td>
      <td>11 Sep 2025</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition danger" markdown="1">
<p class="admonition-title">🚨 Neither shortcut is fully right</p>

- With `dayfirst=True`, `2025-04-03` became **4 March** instead of 3 April. The flag also flipped the clean ISO dates!
- Without it, `05/01/2025` became **1 May** instead of 5 January.

Is `05/01` the 5th of January (Nepal/UK style) or May 1st (US style)? **The text alone cannot tell you.** You must find out how each source wrote dates (ask the branch, read the documentation) and then tell Pandas *exactly*. Never trust a guess without checking a few rows.

</div>

The safe method is to parse **each known format separately**, then combine the results:


```python
iso_dates   = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")   # 2025-04-03
slash_dates = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")   # 18/04/2025 (day first)
text_dates  = pd.to_datetime(df["date"], format="%b %d %Y", errors="coerce")   # Sep 11 2025

# Take the first format that worked for each row
df["date"] = iso_dates.fillna(slash_dates).fillna(text_dates)
print("Dates that failed to parse:", df["date"].isna().sum())
print("Range:", df["date"].min().date(), "to", df["date"].max().date())
```

    Dates that failed to parse: 0
    Range: 2025-01-01 to 2025-12-30


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Format codes</p>

`%Y` = 4-digit year, `%m` = month number, `%d` = day, `%b` = short month name (Jan, Feb...). Full list: search "strftime cheat sheet".

</div>

## 8. Step 5: Handle missing values (and say WHY)

There is no single right answer. You choose a method and **justify it in writing**. Graders and managers care about the *why*.

| Option | When it makes sense | Risk |
|---|---|---|
| **Drop the row** | Few rows are affected and the value is essential | You lose information |
| **Fill with the median** | A number is missing, and a "typical" value is reasonable | You invent data and hide variation |
| **Fill with "Unknown"** | A category is missing | None really, it is honest |


```python
df.isna().sum()
```




    invoice_id         0
    date               0
    customer           0
    city               0
    category           0
    payment_method    15
    amount_npr        30
    status             0
    dtype: int64



**Decision 1: `payment_method`** is a category. We don't know how these people paid, so we write `"Unknown"` honestly instead of guessing "eSewa".


```python
df["payment_method"] = df["payment_method"].fillna("Unknown")
```

**Decision 2: `amount_npr`** is the money itself. Filling a median would invent revenue that may never have been paid. Let's see what the median fill *would* do before deciding:


```python
median_amount = df["amount_npr"].median()
print("Median amount:", median_amount)
print("Total if we drop missing :", df["amount_npr"].sum())
print("Total if we fill median  :", df["amount_npr"].fillna(median_amount).sum())
```

    Median amount: 2015.0
    Total if we drop missing : 1591460.0
    Total if we fill median  : 1651910.0



```python
# Our choice: drop rows without an amount (30 of 400, about 7.5%) and write the reason down
before = len(df)
df = df.dropna(subset=["amount_npr"])
print(f"Dropped {before - len(df)} rows with no amount. Rows now: {len(df)}")
```

    Dropped 30 rows with no amount. Rows now: 370


<div class="admonition note" markdown="1">
<p class="admonition-title">📝 Example justification (copy this style)</p>

*"30 invoices (7.5%) had no amount. Because the amount is the main value we report, and a guessed amount would distort revenue totals, we removed these rows. Missing payment methods (15 rows) were labelled 'Unknown' so the invoices still count in totals."*

</div>

## 9. Step 6: Check for invalid values

Dirt number 5 hides inside "clean-looking" numbers. Ask common-sense questions:


```python
print("Negative or zero amounts:", (df["amount_npr"] <= 0).sum())
print("Dates outside 2025      :", (df["date"].dt.year != 2025).sum())
df["amount_npr"].describe().round(0)
```

    Negative or zero amounts: 0
    Dates outside 2025      : 0





    count      370.0
    mean      4301.0
    std       7094.0
    min        120.0
    25%       1038.0
    50%       2015.0
    75%       3825.0
    max      39920.0
    Name: amount_npr, dtype: float64



The maximum (about NPR 40,000) is large but believable for a tuition fee, so we keep it. **An outlier is not automatically an error**: check the context before deleting.

## 10. Before vs after


```python
print(f"Rows      : {len(raw)} -> {len(df)}")
print(f"Missing   : {raw.isna().sum().sum()} -> {df.isna().sum().sum()}")
print(f"Duplicates: {raw.duplicated().sum()} -> {df.duplicated().sum()}")
print(f"Cities    : {raw['city'].nunique()} spellings -> {df['city'].nunique()}")
print(f"Statuses  : {raw['status'].nunique()} spellings -> {df['status'].nunique()}")
```

    Rows      : 425 -> 370
    Missing   : 47 -> 0
    Duplicates: 25 -> 0
    Cities    : 14 spellings -> 7
    Statuses  : 6 spellings -> 3



```python
df.dtypes
```




    invoice_id                   str
    date              datetime64[us]
    customer                     str
    city                         str
    category                     str
    payment_method               str
    amount_npr               float64
    status                       str
    dtype: object



## 11. Tidy data in plain words

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the tidy khata</p>

A tidy shop ledger follows three simple rules:

1. **Each row is one thing** (one invoice).
2. **Each column is one kind of fact** (date, city, amount), with one type of value.
3. **Each cell has one value** (not "1200 + 300" or "Ktm/Patan").

Our cleaned `df` now follows all three. Tidy data is the easiest to filter, group, chart and feed into machine learning.

</div>

## 12. Merging: adding information from another table

The province of each city is not in our data, but we can build a tiny **lookup table** and **merge** it in, like Excel's `VLOOKUP`.


```python
provinces = pd.DataFrame({
    "city":     ["Kathmandu", "Lalitpur", "Bhaktapur", "Chitlang", "Hetauda", "Pokhara", "Biratnagar"],
    "province": ["Bagmati", "Bagmati", "Bagmati", "Bagmati", "Bagmati", "Gandaki", "Koshi"],
})
df = df.merge(provinces, on="city", how="left")
df[["invoice_id", "city", "province"]].head()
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
      <th>invoice_id</th>
      <th>city</th>
      <th>province</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1178</td>
      <td>Lalitpur</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1094</td>
      <td>Kathmandu</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1360</td>
      <td>Bhaktapur</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1548</td>
      <td>Pokhara</td>
      <td>Gandaki</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1220</td>
      <td>Biratnagar</td>
      <td>Koshi</td>
    </tr>
  </tbody>
</table>
</div>



`how="left"` keeps **every invoice**, even if a city is missing in the lookup table (it would get `NaN`). This is one more reason to clean the city names first: `"KTM"` would not have matched `"Kathmandu"`.


```python
print("Invoices with no province found:", df["province"].isna().sum())
```

    Invoices with no province found: 0


## 13. Grouping and reshaping with `pivot_table`

A **pivot table** reshapes long data into a summary grid, exactly like Excel's PivotTable.


```python
# Total amount by province (rows) and status (columns)
pd.pivot_table(df, values="amount_npr", index="province", columns="status",
               aggfunc="sum", fill_value=0).round(0)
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
      <th>status</th>
      <th>Late</th>
      <th>Paid</th>
      <th>Pending</th>
    </tr>
    <tr>
      <th>province</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Bagmati</th>
      <td>166200.0</td>
      <td>853960.0</td>
      <td>97090.0</td>
    </tr>
    <tr>
      <th>Gandaki</th>
      <td>34060.0</td>
      <td>219230.0</td>
      <td>15730.0</td>
    </tr>
    <tr>
      <th>Koshi</th>
      <td>34680.0</td>
      <td>156240.0</td>
      <td>14270.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Monthly totals: make a month column, then group
df["month"] = df["date"].dt.month
df.groupby("month")["amount_npr"].sum().head(6)
```




    month
    1    159490.0
    2    143670.0
    3    165770.0
    4     78300.0
    5     79420.0
    6    125540.0
    Name: amount_npr, dtype: float64



### ✍️ Your turn

Make a pivot table showing the **number** of invoices (use `aggfunc="count"`) for each `category` (rows) and `payment_method` (columns).


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
pd.pivot_table(df, values="invoice_id", index="category", columns="payment_method",
               aggfunc="count", fill_value=0)
```

</details>

## 14. The whole pipeline in one function

Cleaning by hand is fine to learn, but next month the branch sends a new messy file. A **function** lets you repeat every step with one line. That is a **pipeline**.


```python
def clean_invoices(raw_df):
    """Take the raw messy invoices and return a clean, tidy copy."""
    out = raw_df.copy()

    # 1. Duplicates
    out = out.drop_duplicates()

    # 2. Inconsistent text
    out["city"] = out["city"].str.strip().str.title().replace({"Ktm": "Kathmandu", "Patan": "Lalitpur"})
    out["status"] = out["status"].str.strip().str.title()

    # 3. Wrong types: amounts
    text = out["amount_npr"].str.replace("Rs.", "", regex=False).str.replace(",", "", regex=False).str.strip()
    out["amount_npr"] = pd.to_numeric(text, errors="coerce")

    # 4. Dates: each known format separately
    iso = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="coerce")
    slash = pd.to_datetime(out["date"], format="%d/%m/%Y", errors="coerce")
    words = pd.to_datetime(out["date"], format="%b %d %Y", errors="coerce")
    out["date"] = iso.fillna(slash).fillna(words)

    # 5. Missing values (see written justification above)
    out["payment_method"] = out["payment_method"].fillna("Unknown")
    out = out.dropna(subset=["amount_npr"])

    return out.sort_values("date").reset_index(drop=True)
```


```python
clean = clean_invoices(raw)
print(clean.shape)
clean.head()
```

    (370, 8)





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
      <th>invoice_id</th>
      <th>date</th>
      <th>customer</th>
      <th>city</th>
      <th>category</th>
      <th>payment_method</th>
      <th>amount_npr</th>
      <th>status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1024</td>
      <td>2025-01-01</td>
      <td>Dipesh Shrestha</td>
      <td>Pokhara</td>
      <td>Mobile Recharge</td>
      <td>eSewa</td>
      <td>680.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1358</td>
      <td>2025-01-03</td>
      <td>Dipesh Joshi</td>
      <td>Kathmandu</td>
      <td>Mobile Recharge</td>
      <td>Bank Transfer</td>
      <td>360.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1123</td>
      <td>2025-01-04</td>
      <td>Bikash Bhandari</td>
      <td>Pokhara</td>
      <td>Hotel Booking</td>
      <td>Cash</td>
      <td>7000.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1025</td>
      <td>2025-01-04</td>
      <td>Manisha Limbu</td>
      <td>Lalitpur</td>
      <td>Mobile Recharge</td>
      <td>Khalti</td>
      <td>830.0</td>
      <td>Pending</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1231</td>
      <td>2025-01-05</td>
      <td>Sagar Maharjan</td>
      <td>Chitlang</td>
      <td>Hotel Booking</td>
      <td>Bank Transfer</td>
      <td>7930.0</td>
      <td>Paid</td>
    </tr>
  </tbody>
</table>
</div>



Finally, save the clean table so your team (or the next notebook) can use it. Run this in Colab, then find the file in the 📁 **Files** panel on the left and download it:

```py
clean.to_csv("wallet_invoices_clean.csv", index=False)
```

## 🎲 Class activity: "Dirty data detectives"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. In pairs, each student writes **10 fake kirana pasal sales** on paper: date, customer, item, amount. Write them the way people *really* write in a hurry: "Rs 500", "5 hundred", "ktm", missing dates, the same sale twice.
2. Swap papers. Your partner must find and **label each problem** with one of the 5 kinds of dirt (M = missing, D = duplicate, T = wrong type, I = inconsistent text, X = invalid).
3. For each problem, write the Pandas tool you would use (`drop_duplicates`, `str.title`, `to_numeric`...).
4. The pair that finds the most correct problems wins a round of chiya ☕.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Cleaning `raw` directly.** Always work on a copy so you can start again.
- **Forgetting to save the result:** `df["city"].str.title()` alone changes nothing. Write `df["city"] = df["city"].str.title()`.
- **`.replace("Rs.", "")` without `regex=False`:** the dot can mean "any character" in patterns. Be explicit.
- **Trusting `format="mixed"` blindly.** Check a few dates you know the answer to.
- **Filling everything with 0.** A missing amount is not a free invoice. Zero changes averages and totals.
- **Cleaning without writing down why.** Your report must explain each decision.

</div>

## ✅ Quick quiz

**1.** Name the 5 kinds of dirty data.

<details markdown="1">
<summary>👀 Answer</summary>

Missing values, duplicates, wrong types, inconsistent text, and invalid/outlier values.

</details>

**2.** Why did `raw["amount_npr"].sum()` fail?

<details markdown="1">
<summary>👀 Answer</summary>

Because the column was **text** (some values were like `"Rs. 3,840"`). Text cannot be added like numbers. We removed `"Rs."` and commas and used `pd.to_numeric(..., errors="coerce")`.

</details>

**3.** Is `03/04/2025` the 3rd of April or the 4th of March?

<details markdown="1">
<summary>👀 Answer</summary>

**It depends on the source.** Day-first (Nepal, UK) gives 3 April; month-first (US) gives 4 March. You must find out how the data was entered and parse with an explicit format such as `format="%d/%m/%Y"`.

</details>

**4.** A survey has a missing "district" for 20 people. Drop, median or "Unknown"?

<details markdown="1">
<summary>👀 Answer</summary>

**"Unknown"**: it is a category, so a median makes no sense, and dropping would throw away their other answers. Write that reason down.

</details>

## 📝 Assignment connection: Lab "Data Pre-processing and Cleaning Pipeline" (5%)

You will get a messy dataset similar to today's. Use this checklist, which follows the rubric:

- [ ] **Loading & inspection:** `head()`, `info()`, `shape`, `isna().sum()`. *(10%)*
- [ ] **Identify issues:** list every problem you found, grouped by the 5 kinds of dirt, with counts. *(20%)*
- [ ] **Date standardisation:** convert to real dates, explain the formats you found and how you handled ambiguity. *(15%)*
- [ ] **Missing values:** handle each column and **justify** drop vs fill. *(15%)*
- [ ] **Duplicates:** show them, remove them, report how many. *(10%)*
- [ ] **Pipeline & tidy dataset:** one `clean_...()` function and a saved clean CSV. *(10%)*
- [ ] **Documentation:** justification of every step plus a short before/after summary. *(10%)*
- [ ] **Notebook quality:** headings, comments, all cells run top to bottom. *(5%)*
- [ ] **Accountability:** your own work; note any AI tools you used and how. *(5%)*

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Tip for a high grade</p>

Finish with a **before/after table** like section 10 and three sentences: what was wrong, what you did, and what you would ask the data owner to fix at the source.

</div>

## 📚 Go further

- Course Reader: **Module 03** (pp. 95–114) and **Module 07 – Data Cleaning** (pp. 219–258).
- [Pandas user guide: Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).
- [Pandas user guide: Merge, join and concatenate](https://pandas.pydata.org/docs/user_guide/merging.html).
- [Tidy Data (Hadley Wickham, plain-language paper)](https://vita.had.co.nz/papers/tidy-data.pdf).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Missing value (`NaN`) | An empty cell, "Not a Number" |
| Duplicate | A row that appears more than once |
| Data type (dtype) | Whether a column holds numbers, text, dates... |
| Coerce | Force a conversion, putting `NaN` where it fails |
| Parse | Read text and turn it into a real date or number |
| Outlier | A value far from the rest, maybe an error, maybe real |
| Tidy data | One row per thing, one column per fact, one value per cell |
| Merge | Join two tables on a shared column, like VLOOKUP |
| Pivot table | A summary grid of rows × columns |
| Pipeline | A repeatable sequence of cleaning steps in one function |
