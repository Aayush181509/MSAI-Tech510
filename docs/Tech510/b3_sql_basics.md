# Bonus — SQL Basics with Python

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/b3_sql_basics.ipynb)

**Big idea:** SQL is the language almost every company uses to ask questions of its databases. If you know pandas, you already know the *ideas*; SQL just says them in polite English-like sentences.

<div class="admonition note" markdown="1">
<p class="admonition-title">📌 Bonus topic</p>

This is a **bonus / reference page**. **CLO3** says you will "apply Python **and SQL** to analyse, manipulate and manage data", but no session teaches SQL. This page fills that gap. It builds directly on **Session 1.2 (NumPy & Pandas)**.

</div>

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this page you can:

- Explain what a **database**, a **table** and **SQL** are.
- Write `SELECT`, `WHERE`, `ORDER BY` and `LIMIT` queries.
- Summarise with **aggregate functions**, `GROUP BY` and `HAVING`.
- Combine two tables with a **JOIN**.
- Translate between **SQL and pandas** in both directions.

</div>

🧭 **Where we are:** You can filter and group a DataFrame in pandas. Now you will do the same things in SQL, using the same invoice dataset, so you can compare them side by side.

## ▶️ Setup


```python
# ▶️ SETUP — just run this cell (Shift + Enter). No need to understand it yet.
import os
import sqlite3
import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/Aayush181509/MSAI-Tech510/main/data/"

def load_data(name):
    """Load a course dataset: local copy if present, otherwise from GitHub (Colab)."""
    local_path = os.path.join("..", "data", name)
    return pd.read_csv(local_path if os.path.exists(local_path) else DATA_URL + name)

invoices = load_data("wallet_invoices.csv")
print("Ready!", len(invoices), "invoices loaded into pandas.")
```

    Ready! 600 invoices loaded into pandas.


## 1. What is a database? What is SQL?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the bank's ledger room</p>

Imagine the back room of a big bank branch in New Road. It is full of **ledgers** (big record books): one for customers, one for accounts, one for transactions. That room is a **database**, and each ledger is a **table**.

You are not allowed to walk in and flip through the books yourself. Instead you fill in a **request slip** and hand it to the clerk: *"Please give me all transactions over NPR 10,000 from Pokhara, newest first."* The clerk fetches exactly that.

**SQL** (Structured Query Language, often said "sequel") is that polite request slip. The **database software** is the clerk.

</div>

| Word | Excel / pandas equivalent |
|---|---|
| **Database** | A whole workbook (many sheets) |
| **Table** | One sheet / one DataFrame |
| **Row** (record) | One row |
| **Column** (field) | One column |
| **Query** | A question you ask, written in SQL |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 SQL in Nepal's industry</p>

Banks, insurance companies, telecoms (Nepal Telecom, Ncell), hospitals and the core systems behind digital wallets like **eSewa** and **Khalti** all keep their data in databases such as Oracle, Microsoft SQL Server, PostgreSQL or MySQL. In data analyst job adverts in Kathmandu, **SQL is one of the most requested skills**, often listed before Python.

</div>

## 2. Creating a small database inside Python

We'll use **SQLite**, a tiny database that comes built into Python (`sqlite3`). Nothing to install. We create it **in memory**, which means it lives only while this notebook is running.


```python
# 1) Open an empty database in memory (the empty ledger room)
conn = sqlite3.connect(":memory:")

# 2) Copy our pandas DataFrame into a database table called "invoices"
invoices.to_sql("invoices", conn, index=False)
print("Table 'invoices' created.")
```

    Table 'invoices' created.


Next, a small helper so every SQL query comes back as a nice pandas table.


```python
def sql(query):
    """Run an SQL query on our database and return the result as a DataFrame."""
    return pd.read_sql_query(query, conn)

sql("SELECT * FROM invoices LIMIT 5")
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



**What this tells us:** `SELECT *` means "all columns", `FROM invoices` names the table, and `LIMIT 5` asks for only 5 rows. It is the SQL version of `invoices.head()`.

## 3. SELECT: choosing columns


```python
# SQL
sql("SELECT customer, category, amount_npr FROM invoices LIMIT 5")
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




```python
# The same thing in pandas
invoices[["customer", "category", "amount_npr"]].head(5)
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



<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 SQL writing style</p>

- SQL keywords are usually written in CAPITALS (`SELECT`, `FROM`, `WHERE`). This is a habit for readability, not a rule.
- Text values go in **single quotes**: `'Pokhara'`.
- Long queries can be split over many lines using Python's triple quotes `"""..."""`.

</div>

## 4. WHERE: filtering rows


```python
# SQL: only late payments from Pokhara
sql("""
SELECT invoice_id, customer, city, amount_npr, status
FROM invoices
WHERE city = 'Pokhara' AND status = 'Late'
""")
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
      <th>customer</th>
      <th>city</th>
      <th>amount_npr</th>
      <th>status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1395</td>
      <td>Prakash Bhandari</td>
      <td>Pokhara</td>
      <td>2240.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1398</td>
      <td>Pooja Shrestha</td>
      <td>Pokhara</td>
      <td>1380.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1494</td>
      <td>Nabin Sharma</td>
      <td>Pokhara</td>
      <td>1330.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1109</td>
      <td>Srijana Shrestha</td>
      <td>Pokhara</td>
      <td>1680.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1422</td>
      <td>Dipesh Magar</td>
      <td>Pokhara</td>
      <td>2430.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>5</th>
      <td>INV-1065</td>
      <td>Anjali Thapa</td>
      <td>Pokhara</td>
      <td>900.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>6</th>
      <td>INV-1090</td>
      <td>Dipesh Karki</td>
      <td>Pokhara</td>
      <td>1070.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>7</th>
      <td>INV-1598</td>
      <td>Dipesh Limbu</td>
      <td>Pokhara</td>
      <td>550.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>8</th>
      <td>INV-1021</td>
      <td>Pooja Shrestha</td>
      <td>Pokhara</td>
      <td>120.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>9</th>
      <td>INV-1067</td>
      <td>Rita Adhikari</td>
      <td>Pokhara</td>
      <td>4960.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>10</th>
      <td>INV-1083</td>
      <td>Sagar Maharjan</td>
      <td>Pokhara</td>
      <td>13040.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>11</th>
      <td>INV-1070</td>
      <td>Suman Shrestha</td>
      <td>Pokhara</td>
      <td>1280.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>12</th>
      <td>INV-1482</td>
      <td>Hari Pokharel</td>
      <td>Pokhara</td>
      <td>1870.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>13</th>
      <td>INV-1376</td>
      <td>Srijana Joshi</td>
      <td>Pokhara</td>
      <td>19800.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>14</th>
      <td>INV-1508</td>
      <td>Manisha Khadka</td>
      <td>Pokhara</td>
      <td>3750.0</td>
      <td>Late</td>
    </tr>
  </tbody>
</table>
</div>




```python
# pandas equivalent
invoices[(invoices["city"] == "Pokhara") & (invoices["status"] == "Late")][
    ["invoice_id", "customer", "city", "amount_npr", "status"]]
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
      <th>customer</th>
      <th>city</th>
      <th>amount_npr</th>
      <th>status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>57</th>
      <td>INV-1395</td>
      <td>Prakash Bhandari</td>
      <td>Pokhara</td>
      <td>2240.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>68</th>
      <td>INV-1398</td>
      <td>Pooja Shrestha</td>
      <td>Pokhara</td>
      <td>1380.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>97</th>
      <td>INV-1494</td>
      <td>Nabin Sharma</td>
      <td>Pokhara</td>
      <td>1330.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>104</th>
      <td>INV-1109</td>
      <td>Srijana Shrestha</td>
      <td>Pokhara</td>
      <td>1680.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>136</th>
      <td>INV-1422</td>
      <td>Dipesh Magar</td>
      <td>Pokhara</td>
      <td>2430.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>185</th>
      <td>INV-1065</td>
      <td>Anjali Thapa</td>
      <td>Pokhara</td>
      <td>900.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>192</th>
      <td>INV-1090</td>
      <td>Dipesh Karki</td>
      <td>Pokhara</td>
      <td>1070.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>218</th>
      <td>INV-1598</td>
      <td>Dipesh Limbu</td>
      <td>Pokhara</td>
      <td>550.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>255</th>
      <td>INV-1021</td>
      <td>Pooja Shrestha</td>
      <td>Pokhara</td>
      <td>120.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>303</th>
      <td>INV-1067</td>
      <td>Rita Adhikari</td>
      <td>Pokhara</td>
      <td>4960.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>309</th>
      <td>INV-1083</td>
      <td>Sagar Maharjan</td>
      <td>Pokhara</td>
      <td>13040.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>362</th>
      <td>INV-1070</td>
      <td>Suman Shrestha</td>
      <td>Pokhara</td>
      <td>1280.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>399</th>
      <td>INV-1482</td>
      <td>Hari Pokharel</td>
      <td>Pokhara</td>
      <td>1870.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>482</th>
      <td>INV-1376</td>
      <td>Srijana Joshi</td>
      <td>Pokhara</td>
      <td>19800.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>529</th>
      <td>INV-1508</td>
      <td>Manisha Khadka</td>
      <td>Pokhara</td>
      <td>3750.0</td>
      <td>Late</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

In SQL, a single `=` is used to compare (not `==` like pandas). What do you think `IN ('eSewa', 'Khalti')` does?

</div>


```python
# IN works like pandas .isin(); BETWEEN works for ranges (including both ends)
sql("""
SELECT COUNT(*) AS wallet_payments
FROM invoices
WHERE payment_method IN ('eSewa', 'Khalti')
  AND amount_npr BETWEEN 1000 AND 5000
""")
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
      <th>wallet_payments</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>214</td>
    </tr>
  </tbody>
</table>
</div>



## 5. ORDER BY and LIMIT: sorting and top-N


```python
# The 5 biggest invoices
sql("""
SELECT invoice_id, customer, category, amount_npr
FROM invoices
ORDER BY amount_npr DESC
LIMIT 5
""")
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
      <th>customer</th>
      <th>category</th>
      <th>amount_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1248</td>
      <td>Kabita Shrestha</td>
      <td>Tuition Fee</td>
      <td>39920.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1043</td>
      <td>Manisha Khadka</td>
      <td>Tuition Fee</td>
      <td>39860.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1438</td>
      <td>Sagar Sharma</td>
      <td>Tuition Fee</td>
      <td>39250.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1491</td>
      <td>Sunita Pokharel</td>
      <td>Tuition Fee</td>
      <td>38840.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1296</td>
      <td>Kabita Shrestha</td>
      <td>Tuition Fee</td>
      <td>38490.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# pandas equivalent
invoices.sort_values("amount_npr", ascending=False).head(5)[
    ["invoice_id", "customer", "category", "amount_npr"]]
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
      <th>customer</th>
      <th>category</th>
      <th>amount_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>32</th>
      <td>INV-1248</td>
      <td>Kabita Shrestha</td>
      <td>Tuition Fee</td>
      <td>39920.0</td>
    </tr>
    <tr>
      <th>98</th>
      <td>INV-1043</td>
      <td>Manisha Khadka</td>
      <td>Tuition Fee</td>
      <td>39860.0</td>
    </tr>
    <tr>
      <th>511</th>
      <td>INV-1438</td>
      <td>Sagar Sharma</td>
      <td>Tuition Fee</td>
      <td>39250.0</td>
    </tr>
    <tr>
      <th>426</th>
      <td>INV-1491</td>
      <td>Sunita Pokharel</td>
      <td>Tuition Fee</td>
      <td>38840.0</td>
    </tr>
    <tr>
      <th>70</th>
      <td>INV-1296</td>
      <td>Kabita Shrestha</td>
      <td>Tuition Fee</td>
      <td>38490.0</td>
    </tr>
  </tbody>
</table>
</div>



`DESC` means descending (biggest first). `ASC` (the default) means smallest first.

### ✍️ Your turn

Write an SQL query that shows the **10 most recent** Electricity Bill invoices (newest date first), with the columns `date`, `customer` and `amount_npr`.


```python
# ✍️ Write your code below
# Hint: WHERE category = '...'   ORDER BY date DESC   LIMIT 10
# sql("""  your query here  """)


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
sql("""
SELECT date, customer, amount_npr
FROM invoices
WHERE category = 'Electricity Bill'
ORDER BY date DESC
LIMIT 10
""")
```

</details>

## 6. Aggregate functions: totals and averages

**Aggregate** means "squash many rows into one number". The five you'll use most: `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`.


```python
sql("""
SELECT COUNT(*)          AS num_invoices,
       SUM(amount_npr)   AS total_npr,
       AVG(amount_npr)   AS average_npr,
       MIN(amount_npr)   AS smallest_npr,
       MAX(amount_npr)   AS biggest_npr
FROM invoices
""")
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
      <th>num_invoices</th>
      <th>total_npr</th>
      <th>average_npr</th>
      <th>smallest_npr</th>
      <th>biggest_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>600</td>
      <td>2648690.0</td>
      <td>4414.483333</td>
      <td>100.0</td>
      <td>39920.0</td>
    </tr>
  </tbody>
</table>
</div>



`AS` gives the result column a friendly name, like renaming a column in Excel.


```python
# pandas equivalent
invoices["amount_npr"].agg(["count", "sum", "mean", "min", "max"])
```




    count    6.000000e+02
    sum      2.648690e+06
    mean     4.414483e+03
    min      1.000000e+02
    max      3.992000e+04
    Name: amount_npr, dtype: float64



## 7. GROUP BY and HAVING: totals per group

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the sahakari meeting</p>

At the end of the year, the **sahakari** (cooperative) treasurer sorts all receipts into piles **by ward**, adds up each pile, and reads out only the wards that saved **more than NPR 5 lakh**.

- Sorting into piles and adding up = **GROUP BY** with `SUM`.
- "Only read out piles above 5 lakh" = **HAVING** (a filter applied *after* grouping).

</div>


```python
# Total and count per payment method, biggest first
sql("""
SELECT payment_method,
       COUNT(*)        AS num_invoices,
       SUM(amount_npr) AS total_npr
FROM invoices
GROUP BY payment_method
ORDER BY total_npr DESC
""")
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
      <th>payment_method</th>
      <th>num_invoices</th>
      <th>total_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>eSewa</td>
      <td>232</td>
      <td>969720.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Khalti</td>
      <td>150</td>
      <td>746360.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Bank Transfer</td>
      <td>133</td>
      <td>577660.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cash</td>
      <td>85</td>
      <td>354950.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# pandas equivalent
(invoices.groupby("payment_method")["amount_npr"]
         .agg(num_invoices="count", total_npr="sum")
         .sort_values("total_npr", ascending=False))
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
      <th>num_invoices</th>
      <th>total_npr</th>
    </tr>
    <tr>
      <th>payment_method</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>eSewa</th>
      <td>232</td>
      <td>969720.0</td>
    </tr>
    <tr>
      <th>Khalti</th>
      <td>150</td>
      <td>746360.0</td>
    </tr>
    <tr>
      <th>Bank Transfer</th>
      <td>133</td>
      <td>577660.0</td>
    </tr>
    <tr>
      <th>Cash</th>
      <td>85</td>
      <td>354950.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# HAVING: only cities with more than 60 invoices
sql("""
SELECT city, COUNT(*) AS num_invoices, ROUND(AVG(amount_npr)) AS avg_npr
FROM invoices
GROUP BY city
HAVING COUNT(*) > 60
ORDER BY num_invoices DESC
""")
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
      <th>city</th>
      <th>num_invoices</th>
      <th>avg_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Kathmandu</td>
      <td>177</td>
      <td>4079.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Pokhara</td>
      <td>100</td>
      <td>4347.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Lalitpur</td>
      <td>91</td>
      <td>5138.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Biratnagar</td>
      <td>64</td>
      <td>4687.0</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 WHERE vs HAVING</p>

- **WHERE** filters **rows before** grouping ("only look at Paid invoices").
- **HAVING** filters **groups after** grouping ("only show cities with more than 50 invoices").

</div>

### ✍️ Your turn

For **Late** invoices only, show the total late amount per **category**, but only categories where the late total is **more than NPR 50,000**. Biggest first.


```python
# ✍️ Write your code below
# Hint: WHERE ... GROUP BY ... HAVING SUM(...) > 50000 ORDER BY ...


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
sql("""
SELECT category, SUM(amount_npr) AS late_total_npr
FROM invoices
WHERE status = 'Late'
GROUP BY category
HAVING SUM(amount_npr) > 50000
ORDER BY late_total_npr DESC
""")
```

</details>

## 8. JOIN: combining two tables

Real databases split information across many tables to avoid repeating it. Our invoices know the **city**, but not the **province**. Let's make a small lookup table.


```python
provinces = pd.DataFrame({
    "city":     ["Kathmandu", "Lalitpur", "Bhaktapur", "Chitlang", "Hetauda", "Pokhara", "Biratnagar"],
    "province": ["Bagmati", "Bagmati", "Bagmati", "Bagmati", "Bagmati", "Gandaki", "Koshi"],
})
provinces.to_sql("provinces", conn, index=False)
sql("SELECT * FROM provinces")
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
      <th>city</th>
      <th>province</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Kathmandu</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Lalitpur</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Bhaktapur</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Chitlang</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Hetauda</td>
      <td>Bagmati</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Pokhara</td>
      <td>Gandaki</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Biratnagar</td>
      <td>Koshi</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: matching two lists</p>

You have the class attendance list (roll number, name) and the SEE result sheet (roll number, marks). To make a report card, you **match rows that share the same roll number**. That matching is a **JOIN**, and the roll number is the **key**.

</div>


```python
# Total amount per province: join invoices to provinces on the city column
sql("""
SELECT p.province,
       COUNT(*)          AS num_invoices,
       SUM(i.amount_npr) AS total_npr
FROM invoices AS i
JOIN provinces AS p ON i.city = p.city
GROUP BY p.province
ORDER BY total_npr DESC
""")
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
      <th>province</th>
      <th>num_invoices</th>
      <th>total_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Bagmati</td>
      <td>436</td>
      <td>1914000.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Gandaki</td>
      <td>100</td>
      <td>434720.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Koshi</td>
      <td>64</td>
      <td>299970.0</td>
    </tr>
  </tbody>
</table>
</div>



`i` and `p` are short nicknames (aliases) for the two tables, so we can write `i.city` ("city from invoices") instead of the full name.


```python
# pandas equivalent: merge, then groupby
merged = invoices.merge(provinces, on="city", how="inner")
merged.groupby("province")["amount_npr"].agg(num_invoices="count", total_npr="sum").sort_values(
    "total_npr", ascending=False)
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
      <th>num_invoices</th>
      <th>total_npr</th>
    </tr>
    <tr>
      <th>province</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Bagmati</th>
      <td>436</td>
      <td>1914000.0</td>
    </tr>
    <tr>
      <th>Gandaki</th>
      <td>100</td>
      <td>434720.0</td>
    </tr>
    <tr>
      <th>Koshi</th>
      <td>64</td>
      <td>299970.0</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Types of JOIN (one line each)</p>

- **INNER JOIN** (or just `JOIN`): keep only rows that match in both tables.
- **LEFT JOIN**: keep every row from the left table, filling blanks where there's no match.
- In pandas, these are `merge(..., how="inner")` and `merge(..., how="left")`.

</div>

## 9. Reading an SQL error


```python
try:
    sql("SELECT amount FROM invoices")    # wrong column name
except Exception as error:
    print(type(error).__name__, ":", error)
    print("👉 Fix: check the column names with  sql('PRAGMA table_info(invoices)')")
```

    DatabaseError : Execution failed on sql 'SELECT amount FROM invoices': no such column: amount
    👉 Fix: check the column names with  sql('PRAGMA table_info(invoices)')



```python
# A handy way to list a table's columns in SQLite
sql("PRAGMA table_info(invoices)")[["name", "type"]]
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
      <th>name</th>
      <th>type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>invoice_id</td>
      <td>TEXT</td>
    </tr>
    <tr>
      <th>1</th>
      <td>date</td>
      <td>TEXT</td>
    </tr>
    <tr>
      <th>2</th>
      <td>customer</td>
      <td>TEXT</td>
    </tr>
    <tr>
      <th>3</th>
      <td>city</td>
      <td>TEXT</td>
    </tr>
    <tr>
      <th>4</th>
      <td>category</td>
      <td>TEXT</td>
    </tr>
    <tr>
      <th>5</th>
      <td>payment_method</td>
      <td>TEXT</td>
    </tr>
    <tr>
      <th>6</th>
      <td>amount_npr</td>
      <td>REAL</td>
    </tr>
    <tr>
      <th>7</th>
      <td>status</td>
      <td>TEXT</td>
    </tr>
  </tbody>
</table>
</div>



## 10. 📋 Cheat sheet: SQL ↔ pandas

| Task | SQL | pandas |
|---|---|---|
| First 5 rows | `SELECT * FROM t LIMIT 5` | `df.head(5)` |
| Choose columns | `SELECT a, b FROM t` | `df[["a", "b"]]` |
| Filter | `WHERE a = 'x' AND b > 10` | `df[(df.a == "x") & (df.b > 10)]` |
| In a list | `WHERE a IN ('x', 'y')` | `df[df.a.isin(["x", "y"])]` |
| Sort | `ORDER BY a DESC` | `df.sort_values("a", ascending=False)` |
| Count rows | `SELECT COUNT(*) FROM t` | `len(df)` |
| Group totals | `SELECT a, SUM(b) FROM t GROUP BY a` | `df.groupby("a")["b"].sum()` |
| Filter groups | `HAVING SUM(b) > 100` | filter the grouped result afterwards |
| Join | `JOIN t2 ON t.k = t2.k` | `df.merge(df2, on="k")` |

## 🎲 Class activity: "The bank clerk game"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. Five volunteers are the **clerks**. Each holds a printed page of 20 invoices (the "table").
2. The rest of the class writes **request slips** in SQL on paper, for example: `SELECT customer FROM invoices WHERE status = 'Late'`.
3. Clerks must answer **exactly** what the slip asks: no more, no less. If the slip has a mistake (a missing quote, a wrong column), the clerk shouts "ERROR!" and hands it back.
4. Bonus round: one slip with `GROUP BY payment_method`. The clerks must physically sort their pages into piles and count.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Text needs single quotes:** `WHERE city = Pokhara` ❌ → `WHERE city = 'Pokhara'` ✅
- **Order of clauses matters:** `SELECT → FROM → JOIN → WHERE → GROUP BY → HAVING → ORDER BY → LIMIT`.
- **Using WHERE for a group condition:** `WHERE SUM(amount) > 1000` ❌ → use `HAVING`.
- **Selecting a column that is not grouped:** in `GROUP BY city`, every other selected column should be inside `SUM`, `COUNT`, `AVG`, etc.
- **Text matching is exact:** `'esewa'` is not the same as `'eSewa'`.

</div>

## ✅ Quick quiz

**1.** In the bank analogy, what are the database, the table and SQL?

<details markdown="1">
<summary>👀 Answer</summary>

The database is the ledger room, a table is one ledger, and SQL is the request slip you hand to the clerk.

</details>

**2.** Write SQL for: "number of invoices per city".

<details markdown="1">
<summary>👀 Answer</summary>

```py
sql("SELECT city, COUNT(*) AS n FROM invoices GROUP BY city")
```

</details>

**3.** What is the difference between WHERE and HAVING?

<details markdown="1">
<summary>👀 Answer</summary>

WHERE filters individual rows before grouping; HAVING filters groups after grouping.

</details>

**4.** What is the pandas equivalent of `JOIN provinces ON invoices.city = provinces.city`?

<details markdown="1">
<summary>👀 Answer</summary>

`invoices.merge(provinces, on="city")`

</details>

## 📝 Use it in your project

- [ ] Load your project CSV into SQLite with `df.to_sql(...)` and the `sql()` helper.
- [ ] Answer **at least two** of your analysis questions in **both SQL and pandas**, and check the numbers match.
- [ ] Use a `GROUP BY` and, if it makes sense, a `JOIN` with a small lookup table (e.g. city → province, product → category).
- [ ] Mention in your write-up that this is how you would query the company's real database.

## 📚 Go further

- [SQLBolt](https://sqlbolt.com/): short interactive lessons in your browser, perfect for beginners.
- [Mode SQL Tutorial](https://mode.com/sql-tutorial/): practical SQL for data analysts.
- [pandas: comparison with SQL](https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html) (official side-by-side guide).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Database | An organised collection of tables (the ledger room) |
| Table | One set of rows and columns (one ledger) |
| SQL | The language used to ask a database for data |
| Query | One question written in SQL |
| SQLite | A tiny database built into Python |
| Aggregate | Squash many rows into one number (SUM, COUNT, AVG...) |
| GROUP BY | Make piles by a column, then summarise each pile |
| HAVING | Filter the piles after grouping |
| JOIN | Combine two tables by matching a shared key |
| Key | The column used to match rows (like a roll number) |
