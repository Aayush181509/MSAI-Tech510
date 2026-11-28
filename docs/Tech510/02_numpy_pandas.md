# Session 1.2 — NumPy & Pandas: Your First Data Table

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/02_numpy_pandas.ipynb)

**Big idea:** NumPy is a super-fast calculator for lists of numbers, and Pandas is like Excel inside Python. You load a table, ask it questions and get answers in seconds.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- Create and use **NumPy arrays** for fast calculations on money data.
- Build Pandas **Series** and **DataFrames** and load data from a CSV/Excel file.
- **Select, filter and summarise** a real-looking dataset (totals, averages, group totals).

</div>

🧭 **Where we are:** Last session you learned Python basics (variables, `if`, loops). Today we use two *libraries*, which are ready-made toolboxes, to work with whole tables of data. Next session we clean messy data.

## ▶️ Setup

Run the cell below first. Click it and press **Shift + Enter**. It loads our toolboxes and a small helper to open course datasets.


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

print("Ready! NumPy version:", np.__version__, "| Pandas version:", pd.__version__)
```

    Ready! NumPy version: 2.5.5 | Pandas version: 3.1.1


## 1. What is a library?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

Imagine you want to cook dal bhat. You *could* grow the rice, grind the spices and build a stove yourself. Or you can go to the **kirana pasal** and buy ready-made things.

A **library** is the kirana pasal of programming: someone already built the tools, and you just `import` them.

- `import numpy as np` brings in the **calculator** shop (we nickname it `np`).
- `import pandas as pd` brings in the **ledger/table** shop (we nickname it `pd`).

</div>

## 2. NumPy arrays: a whole column of numbers at once

A Python **list** is like a row of steel tiffin boxes: it can hold anything. A NumPy **array** is like an egg tray: every slot holds the **same type** of thing (all numbers). Because of that, NumPy can do maths on the whole tray in one go.


```python
# Electricity bills (NPR) of 5 houses in Chitlang for one month
bills = np.array([850, 1200, 640, 2300, 975])
print(bills)
print("Type:", type(bills))
```

    [ 850 1200  640 2300  975]
    Type: <class 'numpy.ndarray'>


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

NEA adds a 10% service charge to every bill. What do you think `bills * 1.10` will give: one number, or five numbers?

</div>


```python
# Add 10% to EVERY bill — no loop needed!
bills_with_charge = bills * 1.10
print(bills_with_charge)
```

    [ 935.  1320.   704.  2530.  1072.5]


With a normal Python list you would need a `for` loop. NumPy does it in one line, called **vectorisation**. It is also much faster when you have millions of numbers.


```python
# Quick statistics in one line each
print("Total collected :", bills.sum(), "NPR")
print("Average bill    :", bills.mean(), "NPR")
print("Highest bill    :", bills.max(), "NPR")
print("Lowest bill     :", bills.min(), "NPR")
```

    Total collected : 5965 NPR
    Average bill    : 1193.0 NPR
    Highest bill    : 2300 NPR
    Lowest bill     : 640 NPR



```python
# Asking a yes/no question to every bill at once
big_bills = bills > 1000
print(big_bills)              # True / False for each house
print(bills[big_bills])       # keep only the big ones
```

    [False  True False  True False]
    [1200 2300]


### ✍️ Your turn

A tea stall sold these cups of chiya on 7 days: `[120, 135, 98, 160, 210, 230, 145]`. One cup costs NPR 30.

1. Make a NumPy array called `cups`.
2. Calculate the **money earned each day**.
3. Find the **total** money for the week and the **best day's** earnings.


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
cups = np.array([120, 135, 98, 160, 210, 230, 145])
earnings = cups * 30
print(earnings)
print("Week total:", earnings.sum())
print("Best day  :", earnings.max())
```

</details>

## 3. Pandas Series: a labelled column

A **Series** is a NumPy array with **labels** (an *index*), like a column in Excel where every row has a name.


```python
# Plates of momo sold this week, labelled by day
momo = pd.Series([140, 155, 120, 180, 260, 300, 210],
                 index=["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
momo
```




    Sun    140
    Mon    155
    Tue    120
    Wed    180
    Thu    260
    Fri    300
    Sat    210
    dtype: int64




```python
print("Friday sales:", momo["Fri"])
print("Average per day:", momo.mean())
```

    Friday sales: 300
    Average per day: 195.0


## 4. DataFrame: the whole Excel sheet

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

A **DataFrame** is the shopkeeper's **khata (ledger)**:

- Every **row** is one entry (one customer, one invoice, one booking).
- Every **column** is one kind of information (name, date, amount).
- The **index** is the row number written on the left margin.

</div>


```python
# Building a tiny DataFrame by hand (a dictionary: column name -> list of values)
khata = pd.DataFrame({
    "customer": ["Sita", "Ram", "Gita", "Hari"],
    "item":     ["Rice 25kg", "Oil 1L", "Sugar 5kg", "Rice 25kg"],
    "amount":   [2400, 320, 550, 2400],
    "paid":     [True, False, True, False],
})
khata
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
      <th>customer</th>
      <th>item</th>
      <th>amount</th>
      <th>paid</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Sita</td>
      <td>Rice 25kg</td>
      <td>2400</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ram</td>
      <td>Oil 1L</td>
      <td>320</td>
      <td>False</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Gita</td>
      <td>Sugar 5kg</td>
      <td>550</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Hari</td>
      <td>Rice 25kg</td>
      <td>2400</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>



In real life we don't type data by hand. We **load** it from a file.

## 5. Loading a real-looking dataset

Our dataset `wallet_invoices.csv` has **600 bill payments** made in 2025 through eSewa, Khalti, bank transfer or cash. (It is synthetic practice data shaped like the real thing.)


```python
invoices = load_data("wallet_invoices.csv")

# On your own computer you would normally write one of these instead:
# invoices = pd.read_csv("wallet_invoices.csv")
# invoices = pd.read_excel("wallet_invoices.xlsx")
```

### The three "first look" commands

Whenever you open a new dataset, do these three things, like checking a used bike before buying: look at it, check the papers, test the numbers.


```python
# 1) head() — look at the first 5 rows
invoices.head()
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




```python
# 2) info() — the "papers": how many rows, column names, data types, missing values
invoices.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 600 entries, 0 to 599
    Data columns (total 8 columns):
     #   Column          Non-Null Count  Dtype  
    ---  ------          --------------  -----  
     0   invoice_id      600 non-null    str    
     1   date            600 non-null    str    
     2   customer        600 non-null    str    
     3   city            600 non-null    str    
     4   category        600 non-null    str    
     5   payment_method  600 non-null    str    
     6   amount_npr      600 non-null    float64
     7   status          600 non-null    str    
    dtypes: float64(1), str(7)
    memory usage: 37.6 KB



```python
# 3) describe() — quick statistics for the number columns
invoices.describe()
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
      <th>amount_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>600.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>4414.483333</td>
    </tr>
    <tr>
      <th>std</th>
      <td>6879.558315</td>
    </tr>
    <tr>
      <th>min</th>
      <td>100.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>1007.500000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>2160.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>4110.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>39920.000000</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 How to read describe()</p>

- **count**: how many values are filled in.
- **mean**: the average. **50%** is the **median** (the middle value).
- **min / max**: the smallest and biggest values. Always check them for strange numbers.
- **std**: how spread out the numbers are. A big std means the amounts vary a lot.

</div>


```python
# A few more handy questions
print("Shape (rows, columns):", invoices.shape)
print("Column names:", list(invoices.columns))
```

    Shape (rows, columns): (600, 8)
    Column names: ['invoice_id', 'date', 'customer', 'city', 'category', 'payment_method', 'amount_npr', 'status']


## 6. Selecting columns


```python
# One column (gives a Series)
invoices["amount_npr"].head()
```




    0     680.0
    1     360.0
    2    7000.0
    3     830.0
    4    7930.0
    Name: amount_npr, dtype: float64




```python
# Several columns (gives a DataFrame) — note the DOUBLE square brackets
invoices[["customer", "category", "amount_npr"]].head()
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
      <th>customer</th>
      <th>category</th>
      <th>amount_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Dipesh Shrestha</td>
      <td>Mobile Recharge</td>
      <td>680.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Dipesh Joshi</td>
      <td>Mobile Recharge</td>
      <td>360.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Bikash Bhandari</td>
      <td>Hotel Booking</td>
      <td>7000.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Manisha Limbu</td>
      <td>Mobile Recharge</td>
      <td>830.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Sagar Maharjan</td>
      <td>Hotel Booking</td>
      <td>7930.0</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

What will `invoices["payment_method"].value_counts()` show? Guess which method is the most popular before running it.

</div>


```python
invoices["payment_method"].value_counts()
```




    payment_method
    eSewa            232
    Khalti           150
    Bank Transfer    133
    Cash              85
    Name: count, dtype: int64



## 7. Filtering rows (asking questions)

Filtering works like the **filter button in Excel**. You write a condition, and Pandas keeps only the rows where it is `True`.


```python
# Only LATE payments
late = invoices[invoices["status"] == "Late"]
print("Number of late invoices:", len(late))
late.head()
```

    Number of late invoices: 86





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
      <th>14</th>
      <td>INV-1030</td>
      <td>2025-01-12</td>
      <td>Rajesh Maharjan</td>
      <td>Kathmandu</td>
      <td>Mobile Recharge</td>
      <td>eSewa</td>
      <td>160.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>15</th>
      <td>INV-1504</td>
      <td>2025-01-13</td>
      <td>Rita Adhikari</td>
      <td>Biratnagar</td>
      <td>Mobile Recharge</td>
      <td>Khalti</td>
      <td>610.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>16</th>
      <td>INV-1235</td>
      <td>2025-01-14</td>
      <td>Gita Magar</td>
      <td>Chitlang</td>
      <td>Groceries</td>
      <td>Bank Transfer</td>
      <td>2350.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>20</th>
      <td>INV-1434</td>
      <td>2025-01-18</td>
      <td>Kabita Bhandari</td>
      <td>Bhaktapur</td>
      <td>Mobile Recharge</td>
      <td>Khalti</td>
      <td>960.0</td>
      <td>Late</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Two conditions: & means AND, | means OR. Put each condition in brackets!
big_late = invoices[(invoices["status"] == "Late") & (invoices["amount_npr"] > 10000)]
big_late[["customer", "category", "amount_npr", "date"]]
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
      <th>customer</th>
      <th>category</th>
      <th>amount_npr</th>
      <th>date</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>95</th>
      <td>Hari Sharma</td>
      <td>Hotel Booking</td>
      <td>14070.0</td>
      <td>2025-03-07</td>
    </tr>
    <tr>
      <th>135</th>
      <td>Prakash Limbu</td>
      <td>Hotel Booking</td>
      <td>12460.0</td>
      <td>2025-03-30</td>
    </tr>
    <tr>
      <th>156</th>
      <td>Anjali Thapa</td>
      <td>Hotel Booking</td>
      <td>14580.0</td>
      <td>2025-04-12</td>
    </tr>
    <tr>
      <th>166</th>
      <td>Manisha Khadka</td>
      <td>Hotel Booking</td>
      <td>14140.0</td>
      <td>2025-04-15</td>
    </tr>
    <tr>
      <th>309</th>
      <td>Sagar Maharjan</td>
      <td>Tuition Fee</td>
      <td>13040.0</td>
      <td>2025-07-17</td>
    </tr>
    <tr>
      <th>332</th>
      <td>Manisha Khadka</td>
      <td>Tuition Fee</td>
      <td>27910.0</td>
      <td>2025-07-27</td>
    </tr>
    <tr>
      <th>366</th>
      <td>Manisha Khadka</td>
      <td>Tuition Fee</td>
      <td>29850.0</td>
      <td>2025-08-23</td>
    </tr>
    <tr>
      <th>395</th>
      <td>Hari Pokharel</td>
      <td>Tuition Fee</td>
      <td>14650.0</td>
      <td>2025-09-07</td>
    </tr>
    <tr>
      <th>482</th>
      <td>Srijana Joshi</td>
      <td>Tuition Fee</td>
      <td>19800.0</td>
      <td>2025-10-23</td>
    </tr>
    <tr>
      <th>525</th>
      <td>Dipesh Limbu</td>
      <td>Tuition Fee</td>
      <td>33720.0</td>
      <td>2025-11-19</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Filter by a list of values with .isin()
wallets = invoices[invoices["payment_method"].isin(["eSewa", "Khalti"])]
print("Payments made by digital wallets:", len(wallets))
```

    Payments made by digital wallets: 382



```python
# Filter by a date range (dates are text here, but YYYY-MM-DD text sorts correctly)
dashain_season = invoices[(invoices["date"] >= "2025-09-20") & (invoices["date"] <= "2025-10-10")]
print("Invoices during Dashain season:", len(dashain_season))
```

    Invoices during Dashain season: 40


### ✍️ Your turn

Find all invoices that are **Hotel Booking** **and** were paid using **Khalti**. How many are there, and what is their total amount?


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
hotel_khalti = invoices[(invoices["category"] == "Hotel Booking") &
                        (invoices["payment_method"] == "Khalti")]
print(len(hotel_khalti), "invoices")
print("Total:", hotel_khalti["amount_npr"].sum(), "NPR")
```

</details>

## 8. Summaries and group totals


```python
print("Total money in all invoices:", invoices["amount_npr"].sum(), "NPR")
print("Average invoice            :", round(invoices["amount_npr"].mean(), 2), "NPR")
print("Median invoice             :", invoices["amount_npr"].median(), "NPR")
```

    Total money in all invoices: 2648690.0 NPR
    Average invoice            : 4414.48 NPR
    Median invoice             : 2160.0 NPR


<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: groupby</p>

At the end of Tihar, a shop owner sorts the receipts into **piles by category** (sweets, clothes, lights), then adds up each pile. That is exactly what `groupby` does:

**split** into piles → **apply** a calculation (sum, mean, count) → **combine** into one small table.

</div>


```python
# Total amount per category, biggest first
invoices.groupby("category")["amount_npr"].sum().sort_values(ascending=False)
```




    category
    Tuition Fee         1066000.0
    Hotel Booking        571510.0
    Groceries            488430.0
    Electricity Bill     236610.0
    Internet Bill        125620.0
    Bus Ticket            98190.0
    Mobile Recharge       62330.0
    Name: amount_npr, dtype: float64




```python
# Several summaries at once
invoices.groupby("payment_method")["amount_npr"].agg(["count", "sum", "mean"]).round(0)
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
      <th>count</th>
      <th>sum</th>
      <th>mean</th>
    </tr>
    <tr>
      <th>payment_method</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Bank Transfer</th>
      <td>133</td>
      <td>577660.0</td>
      <td>4343.0</td>
    </tr>
    <tr>
      <th>Cash</th>
      <td>85</td>
      <td>354950.0</td>
      <td>4176.0</td>
    </tr>
    <tr>
      <th>Khalti</th>
      <td>150</td>
      <td>746360.0</td>
      <td>4976.0</td>
    </tr>
    <tr>
      <th>eSewa</th>
      <td>232</td>
      <td>969720.0</td>
      <td>4180.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Which city has the most LATE payments?
invoices[invoices["status"] == "Late"].groupby("city").size().sort_values(ascending=False)
```




    city
    Kathmandu     31
    Pokhara       15
    Bhaktapur     12
    Lalitpur      12
    Biratnagar    11
    Chitlang       3
    Hetauda        2
    dtype: int64




```python
# NumPy and Pandas work together: e.g. percentage share of each payment method
share = invoices["payment_method"].value_counts(normalize=True) * 100
np.round(share, 1)
```




    payment_method
    eSewa            38.7
    Khalti           25.0
    Bank Transfer    22.2
    Cash             14.2
    Name: proportion, dtype: float64



### ✍️ Your turn

Which **customer** has paid the most money in total? Show the top 5 customers.


```python
# ✍️ Write your code below
# Hint: groupby("customer"), then sum the amount, then sort_values(...).head()


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
invoices.groupby("customer")["amount_npr"].sum().sort_values(ascending=False).head()
```

</details>

## 9. Reading an error message (don't panic!)

Errors are normal. Even professionals see them all day. Read the **last line** first.


```python
try:
    invoices["Amount"]          # wrong column name (capital A, missing _npr)
except KeyError as error:
    print("KeyError:", error)
    print("👉 Fix: check the exact spelling with invoices.columns")
```

    KeyError: 'Amount'
    👉 Fix: check the exact spelling with invoices.columns


## 🎲 Class activity: "Human DataFrame"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (10 minutes)</p>

1. Each student writes on a card: **name**, **district**, **favourite momo** (buff/chicken/veg/jhol), **cups of tea per day**.
2. Students stand in a line. **You are now a DataFrame** and each person is a row.
3. The instructor shouts commands and students act them out:
    - `df.head(3)` → the first 3 people wave.
    - `df[df["momo"] == "jhol"]` → only jhol lovers step forward (**filter**).
    - `df.groupby("district")["tea"].sum()` → students form groups by district and add up their tea cups (**groupby**).
    - `df.describe()` → the class calculates the min, max and average tea cups together.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Forgot to run the setup cell** → `NameError: name 'pd' is not defined`. Run the cells from the top.
- **Single vs double brackets:** `df["a", "b"]` ❌ → `df[["a", "b"]]` ✅
- **`and` / `or` in filters:** use `&` and `|`, and wrap each condition in `( )`.
- **`=` vs `==`:** `=` *stores* a value, `==` *compares* two values.
- **Spelling and capitals matter:** `"esewa"` is not the same as `"eSewa"`.

</div>

## ✅ Quick quiz

**1.** What is the main difference between a Python list and a NumPy array?

<details markdown="1">
<summary>👀 Answer</summary>

A NumPy array holds values of **one type** and can do maths on all of them at once (vectorisation). This makes it much faster and simpler for numbers.

</details>

**2.** You open a new dataset. Which three commands do you run first, and why?

<details markdown="1">
<summary>👀 Answer</summary>

`head()` to look at the rows, `info()` to check columns, types and missing values, and `describe()` to get quick statistics and spot strange numbers.

</details>

**3.** Write the filter for "invoices from Pokhara that are still Pending".

<details markdown="1">
<summary>👀 Answer</summary>

```py
invoices[(invoices["city"] == "Pokhara") & (invoices["status"] == "Pending")]
```

</details>

**4.** In one sentence, what does `groupby` do?

<details markdown="1">
<summary>👀 Answer</summary>

It **splits** the rows into groups, **applies** a calculation to each group and **combines** the results into a small summary table.

</details>

## 📝 Assignment connection: Lab "Data Loading, Exploration and Basic Analysis" (5%)

You will get an invoice/payment dataset (very similar to today's). Use this checklist, which follows the rubric:

- [ ] **Load** the data into a DataFrame and show it worked (`head()`, `shape`). *(15%)*
- [ ] **Inspect** with `head()`, `info()`, `describe()` and **write 2–3 sentences** explaining what you see: types, missing values, ranges. *(15%)*
- [ ] **Select columns and filter** with at least **3 different conditions**: a customer, a date range, a payment status. *(15%)*
- [ ] **Analyse:** total amount, summary statistics, and **group totals** (by customer, category or payment type). *(25%)*
- [ ] **Interpret:** what do the numbers mean for the business? *(15%)*
- [ ] **Notebook quality:** Markdown headings, comments, every cell run with visible output. *(10%)*
- [ ] Clear, professional explanations. *(5%)*

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Tip for a high grade</p>

After **every** output, add a Markdown cell starting with **"What this tells us:"** and write one plain-English sentence. Graders look for interpretation, not just code.

</div>

## 📚 Go further

- Course Reader: **Module 02 – NumPy** (pp. 55–80) and **Module 03 – Pandas** (pp. 81–114).
- [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) (official, short).
- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html).
- [Pandas cheat sheet (PDF)](https://pandas.pydata.org/Pandas_Cheat_Sheet.pdf): print it and keep it next to you.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Library | A ready-made toolbox of code you `import` |
| Array | NumPy's fast "egg tray" of same-type values |
| Vectorisation | Doing a calculation on a whole array at once, no loop |
| Series | One labelled column |
| DataFrame | A whole table (rows × columns), like an Excel sheet |
| Index | The row labels on the left side of a table |
| Filter | Keep only the rows that match a condition |
| groupby | Split into groups → calculate → combine |
