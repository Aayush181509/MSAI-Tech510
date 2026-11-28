# Session 2.1: Exploratory Data Analysis (EDA)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/06_eda.ipynb)

Before you build a model or make a decision, you need to know your data: what it looks like, what is missing, what looks odd and what patterns sit inside it. That getting-to-know-you step is called **Exploratory Data Analysis**.

<div class="admonition note" markdown="1">
<p class="admonition-title">Learning goals</p>

By the end of this session you can:

- Conduct EDA to understand **distributions**, relationships and **outliers** in a dataset.
- Apply the CRISP-DM "Data Understanding" phase to a realistic business dataset.
- Create derived features (feature engineering) such as season, weekend and price per guest.
- Summarise data-quality findings and write early insights in plain English.

Key terms: data exploration, data preparation, feature engineering, insight generation.

</div>

In Module 1 you learned to load, clean and summarise tables with Pandas. Today we start Module 2 by exploring a dataset properly, asking questions of it before drawing conclusions. Next session (2.2) we turn what we find into proper charts with Matplotlib.

## Setup

Run the cell below first (click it and press **Shift + Enter**). It loads the libraries and the helper that opens course datasets.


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

# Today we also draw quick charts, so we load Matplotlib too
import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = (9, 5)
print("Ready")
```

    Ready


## 1. What is EDA, and why bother?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: the health check-up</p>

When you visit a doctor at Bir Hospital, the doctor doesn't start operating the moment you walk in. First they check your height, weight, blood pressure and blood report, and only then decide on a treatment.

EDA is the health check-up for your data. We measure it, look for anything unusual and write down what we see. Only after that do we "treat" it with cleaning, charts or a machine-learning model. It is also a bit like police work: collect the clues first and don't jump to conclusions.

</div>

EDA sits inside **CRISP-DM** (CRoss-Industry Standard Process for Data Mining), the most common recipe for data projects. It has six phases:

| # | Phase | Plain meaning | Homestay example |
|---|---|---|---|
| 1 | Business Understanding | What problem are we solving? | "How can the homestay earn more in the off-season?" |
| 2 | **Data Understanding** | What data do we have, and is it any good? | **Today's session: EDA** |
| 3 | Data Preparation | Clean it and create useful new columns | Fix missing ratings, add a "season" column |
| 4 | Modelling | Build a model | Predict the total bill |
| 5 | Evaluation | Is the model good enough? | Check its errors |
| 6 | Deployment | Use it in real life | The owner uses it to set prices |

Today we spend most of our time in phase 2, with one foot in phase 3 (feature engineering).

## 2. Meet the data: Chitlang homestay bookings

The dataset has 700 bookings at a group of homestays in Chitlang during 2025. Guests come for strawberry picking, boating at Kulekhani, hiking and local wine tasting. (It's synthetic practice data, shaped like the real thing.)


```python
stays = load_data("chitlang_homestay.csv")
stays.head()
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
      <th>booking_id</th>
      <th>check_in</th>
      <th>nights</th>
      <th>guests</th>
      <th>room_type</th>
      <th>guest_origin</th>
      <th>booking_channel</th>
      <th>price_per_night_npr</th>
      <th>activity</th>
      <th>rating</th>
      <th>total_bill_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>CH-2401</td>
      <td>2025-01-02</td>
      <td>5</td>
      <td>1</td>
      <td>Standard</td>
      <td>India</td>
      <td>Booking Website</td>
      <td>2610.0</td>
      <td>Hiking</td>
      <td>3.9</td>
      <td>13050.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>CH-2594</td>
      <td>2025-01-03</td>
      <td>3</td>
      <td>2</td>
      <td>Standard</td>
      <td>Kathmandu Valley</td>
      <td>Facebook</td>
      <td>2550.0</td>
      <td>Strawberry Picking</td>
      <td>4.5</td>
      <td>7650.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>CH-2577</td>
      <td>2025-01-04</td>
      <td>3</td>
      <td>2</td>
      <td>Deluxe</td>
      <td>Other Nepal</td>
      <td>Booking Website</td>
      <td>4050.0</td>
      <td>Hiking</td>
      <td>3.9</td>
      <td>12150.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>CH-2132</td>
      <td>2025-01-04</td>
      <td>3</td>
      <td>4</td>
      <td>Family Cottage</td>
      <td>Kathmandu Valley</td>
      <td>Facebook</td>
      <td>6420.0</td>
      <td>Kulekhani Boating</td>
      <td>3.8</td>
      <td>19260.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>CH-2653</td>
      <td>2025-01-04</td>
      <td>2</td>
      <td>1</td>
      <td>Standard</td>
      <td>Other International</td>
      <td>Facebook</td>
      <td>2580.0</td>
      <td>Strawberry Picking</td>
      <td>3.9</td>
      <td>5160.0</td>
    </tr>
  </tbody>
</table>
</div>



| Column | Meaning |
|---|---|
| `booking_id` | A unique code for each booking |
| `check_in` | The date the guests arrived |
| `nights` | How many nights they stayed |
| `guests` | How many people |
| `room_type` | Standard, Deluxe or Family Cottage |
| `guest_origin` | Where guests came from |
| `booking_channel` | How they booked (Walk-in, Phone, Facebook, Booking Website) |
| `price_per_night_npr` | Room price per night in Nepali rupees |
| `activity` | The main activity they chose |
| `rating` | Guest rating from 1 to 5 stars (some guests did not rate) |
| `total_bill_npr` | nights × price per night |

## 3. Data profiling: the basic check-up

**Data profiling** means making a quick "ID card" for the dataset: its size, column types, number of unique values and missing values.


```python
# Size: (rows, columns)
print("Rows and columns:", stays.shape)
```

    Rows and columns: (700, 11)



```python
# Column types and non-missing counts
stays.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 700 entries, 0 to 699
    Data columns (total 11 columns):
     #   Column               Non-Null Count  Dtype  
    ---  ------               --------------  -----  
     0   booking_id           700 non-null    str    
     1   check_in             700 non-null    str    
     2   nights               700 non-null    int64  
     3   guests               700 non-null    int64  
     4   room_type            700 non-null    str    
     5   guest_origin         700 non-null    str    
     6   booking_channel      700 non-null    str    
     7   price_per_night_npr  700 non-null    float64
     8   activity             556 non-null    str    
     9   rating               680 non-null    float64
     10  total_bill_npr       700 non-null    float64
    dtypes: float64(3), int64(2), str(6)
    memory usage: 60.3 KB


<div class="admonition predict" markdown="1">
<p class="admonition-title">Before you run it</p>

`nunique()` counts how many different values each column has. Which column do you think will have exactly 700 unique values? Which will have only 3?

</div>


```python
# How many different values does each column have?
stays.nunique()
```




    booking_id             700
    check_in               323
    nights                   6
    guests                   6
    room_type                3
    guest_origin             4
    booking_channel          4
    price_per_night_npr    349
    activity                 4
    rating                  24
    total_bill_npr         505
    dtype: int64



`booking_id` has 700 unique values (one per booking, as an ID should), while `room_type` has only 3. A column with very few unique values is usually a category. One with many is usually a number or an ID.


```python
# Missing values per column (count and percentage)
missing = pd.DataFrame({
    "missing_count": stays.isna().sum(),
    "missing_pct": (stays.isna().mean() * 100).round(1),
})
missing[missing["missing_count"] > 0]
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
      <th>missing_count</th>
      <th>missing_pct</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>activity</th>
      <td>144</td>
      <td>20.6</td>
    </tr>
    <tr>
      <th>rating</th>
      <td>20</td>
      <td>2.9</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition predict" markdown="1">
<p class="admonition-title">A clue that is not what it seems</p>

We expected only `rating` to have gaps, but `activity` shows 144 missing values too. Before doing anything, open the original file. In the CSV those guests have the activity written as the word "None", meaning they didn't book any activity. Pandas reads the word `None` as missing by default, so these aren't really missing: they are a real category.

</div>


```python
# Turn those false "missing" values back into a real category
stays["activity"] = stays["activity"].fillna("No activity")
stays["activity"].value_counts()
```




    activity
    Hiking                157
    Strawberry Picking    148
    No activity           144
    Kulekhani Boating     129
    Wine Tasting          122
    Name: count, dtype: int64




```python
# Are there any duplicated bookings?
print("Duplicate rows:", stays.duplicated().sum())
```

    Duplicate rows: 0



```python
# check_in was loaded as text. Convert it to a real date so we can use months and weekdays.
stays["check_in"] = pd.to_datetime(stays["check_in"])
print("First check-in:", stays["check_in"].min().date())
print("Last check-in :", stays["check_in"].max().date())
```

    First check-in: 2025-01-02
    Last check-in : 2025-12-31


<div class="admonition tip" markdown="1">
<p class="admonition-title">Data-quality findings so far</p>

Write these down as you go, the way a doctor keeps notes:

1. 700 rows, 11 columns, no duplicate rows.
2. `rating` has 20 missing values (about 3%). These are guests who didn't leave a rating.
3. `activity` looked missing in 144 rows, but these were guests with no activity. We relabelled them "No activity".
4. `check_in` was stored as text and needed converting to a date.
5. All dates fall inside 2025, as expected.

</div>

## 4. Summary statistics in plain English


```python
stays.describe().round(1)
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
      <th>check_in</th>
      <th>nights</th>
      <th>guests</th>
      <th>price_per_night_npr</th>
      <th>rating</th>
      <th>total_bill_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>700</td>
      <td>700.0</td>
      <td>700.0</td>
      <td>700.0</td>
      <td>680.0</td>
      <td>700.0</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>2025-07-05 16:27:25.714285</td>
      <td>2.3</td>
      <td>2.5</td>
      <td>4061.1</td>
      <td>4.2</td>
      <td>9278.5</td>
    </tr>
    <tr>
      <th>min</th>
      <td>2025-01-02 00:00:00</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>2040.0</td>
      <td>2.7</td>
      <td>2140.0</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>2025-04-05 00:00:00</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>2630.0</td>
      <td>3.8</td>
      <td>4900.0</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>2025-07-10 00:00:00</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>3415.0</td>
      <td>4.2</td>
      <td>7440.0</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>2025-10-04 00:00:00</td>
      <td>3.0</td>
      <td>3.0</td>
      <td>5220.0</td>
      <td>4.5</td>
      <td>12075.0</td>
    </tr>
    <tr>
      <th>max</th>
      <td>2025-12-31 00:00:00</td>
      <td>6.0</td>
      <td>6.0</td>
      <td>8700.0</td>
      <td>5.0</td>
      <td>42840.0</td>
    </tr>
    <tr>
      <th>std</th>
      <td>NaN</td>
      <td>1.1</td>
      <td>1.4</td>
      <td>1661.2</td>
      <td>0.5</td>
      <td>6473.2</td>
    </tr>
  </tbody>
</table>
</div>



### Mean vs median: a billionaire walks into a chiya shop

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way</p>

Five people are drinking tea at a chiya stall in Chitlang. They earn NPR 20,000, 25,000, 30,000, 35,000 and 40,000 a month. The **mean** (average) income is NPR 30,000, and the **median** (middle value) is also NPR 30,000.

Now a billionaire businessman stops his Land Cruiser and walks in for a cup of tea. He earns NPR 5 crore a month, and suddenly the mean income in the shop is more than NPR 70 lakh. Nobody else got any richer, and the median barely moves.

The mean gets pulled around by extreme values. The median describes the typical person and is more honest when there are outliers.

</div>


```python
# Let's check it with code
chiya_shop = pd.Series([20000, 25000, 30000, 35000, 40000])
print("Before the billionaire -> mean:", chiya_shop.mean(), "| median:", chiya_shop.median())

with_billionaire = pd.concat([chiya_shop, pd.Series([50_000_000])])
print("After the billionaire  -> mean:", round(with_billionaire.mean()), "| median:", with_billionaire.median())
```

    Before the billionaire -> mean: 30000.0 | median: 30000.0
    After the billionaire  -> mean: 8358333 | median: 32500.0



```python
# Back to the homestay: compare mean and median of the total bill
bill = stays["total_bill_npr"]
print("Mean total bill  :", round(bill.mean()), "NPR")
print("Median total bill:", round(bill.median()), "NPR")
```

    Mean total bill  : 9278 NPR
    Median total bill: 7440 NPR


The mean bill is clearly higher than the median, which tells us a few big bills (long stays in expensive cottages) pull the average up. If the owner asks what a typical booking looks like, give them the median.

## 5. Distributions: how are the values spread out?

A **distribution** shows how often each value appears. A histogram groups values into bins (like age groups 0–10, 10–20 and so on) and draws a bar for each bin.


```python
# Quick histogram of the price per night
plt.hist(stays["price_per_night_npr"], bins=25, color="#2a9d8f", edgecolor="white")
plt.title("How much do guests pay per night?")
plt.xlabel("Price per night (NPR)")
plt.ylabel("Number of bookings")
plt.show()
```


    
![png](06_eda_files/06_eda_26_0.png)
    


Most bookings pay NPR 2,300–3,300 a night (Standard rooms). There's a smaller bump around NPR 4,000 (Deluxe) and a long, thin tail up to NPR 8,700 (Family Cottages).


```python
# How many nights do people stay?
stays["nights"].value_counts().sort_index()
```




    nights
    1    204
    2    240
    3    164
    4     61
    5     24
    6      7
    Name: count, dtype: int64



### Exercise

Draw a histogram of `total_bill_npr` with 30 bins. Give it a title and axis labels with units. Is it symmetric, or does it have a long tail to the right?


```python
# Write your code below
# Hint: copy the histogram cell above and change the column name

```

<details markdown="1">
<summary>Show answer</summary>

```py
plt.hist(stays["total_bill_npr"], bins=30, color="#e76f51", edgecolor="white")
plt.title("Distribution of total bills")
plt.xlabel("Total bill (NPR)")
plt.ylabel("Number of bookings")
plt.show()
```

It has a long tail to the right (we call this *right-skewed*): most bills are small and a few are very large. That is exactly why the mean is bigger than the median.

</details>

## 6. Categories: counting things

You can't take the average of a text column, but you can count each category.


```python
# Which booking channel is most popular?
stays["booking_channel"].value_counts()
```




    booking_channel
    Facebook           255
    Phone              209
    Booking Website    135
    Walk-in            101
    Name: count, dtype: int64




```python
# The same as percentages
(stays["booking_channel"].value_counts(normalize=True) * 100).round(1)
```




    booking_channel
    Facebook           36.4
    Phone              29.9
    Booking Website    19.3
    Walk-in            14.4
    Name: proportion, dtype: float64




```python
# Where do guests come from?
stays["guest_origin"].value_counts()
```




    guest_origin
    Kathmandu Valley       386
    Other Nepal            132
    India                  111
    Other International     71
    Name: count, dtype: int64



An early insight: Facebook is the biggest booking channel (more than one booking in three), and most guests come from the Kathmandu Valley. The owner should keep that Facebook page active.

## 7. Relationships: do two things move together?

### 7a. groupby: compare groups


```python
# Average price and rating for each room type
stays.groupby("room_type")[["price_per_night_npr", "rating", "guests"]].mean().round(1)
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
      <th>price_per_night_npr</th>
      <th>rating</th>
      <th>guests</th>
    </tr>
    <tr>
      <th>room_type</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Deluxe</th>
      <td>4416.5</td>
      <td>4.1</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>Family Cottage</th>
      <td>6723.2</td>
      <td>4.2</td>
      <td>4.5</td>
    </tr>
    <tr>
      <th>Standard</th>
      <td>2751.6</td>
      <td>4.2</td>
      <td>2.0</td>
    </tr>
  </tbody>
</table>
</div>



### 7b. crosstab: a count table of two categories

A **crosstab** works like an Excel pivot table that counts how often two categories appear together.


```python
# Which channel does each group of guests use?
pd.crosstab(stays["guest_origin"], stays["booking_channel"])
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
      <th>booking_channel</th>
      <th>Booking Website</th>
      <th>Facebook</th>
      <th>Phone</th>
      <th>Walk-in</th>
    </tr>
    <tr>
      <th>guest_origin</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>India</th>
      <td>22</td>
      <td>39</td>
      <td>28</td>
      <td>22</td>
    </tr>
    <tr>
      <th>Kathmandu Valley</th>
      <td>78</td>
      <td>131</td>
      <td>123</td>
      <td>54</td>
    </tr>
    <tr>
      <th>Other International</th>
      <td>14</td>
      <td>29</td>
      <td>20</td>
      <td>8</td>
    </tr>
    <tr>
      <th>Other Nepal</th>
      <td>21</td>
      <td>56</td>
      <td>38</td>
      <td>17</td>
    </tr>
  </tbody>
</table>
</div>



### 7c. Correlation: one number for "move together"

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: correlation</p>

**Correlation** is a number between −1 and +1.

- Close to +1: when one goes up, the other goes up too. More passengers in a microbus means more fare collected.
- Close to −1: when one goes up, the other goes down. Hotter days, fewer plates of jhol momo sold.
- Close to 0: no clear straight-line link, like your SEE roll number and your height.

</div>


```python
# Correlation between all the number columns
stays.select_dtypes("number").corr().round(2)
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
      <th>nights</th>
      <th>guests</th>
      <th>price_per_night_npr</th>
      <th>rating</th>
      <th>total_bill_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>nights</th>
      <td>1.00</td>
      <td>-0.03</td>
      <td>0.05</td>
      <td>-0.04</td>
      <td>0.77</td>
    </tr>
    <tr>
      <th>guests</th>
      <td>-0.03</td>
      <td>1.00</td>
      <td>0.63</td>
      <td>0.04</td>
      <td>0.35</td>
    </tr>
    <tr>
      <th>price_per_night_npr</th>
      <td>0.05</td>
      <td>0.63</td>
      <td>1.00</td>
      <td>-0.01</td>
      <td>0.61</td>
    </tr>
    <tr>
      <th>rating</th>
      <td>-0.04</td>
      <td>0.04</td>
      <td>-0.01</td>
      <td>1.00</td>
      <td>-0.02</td>
    </tr>
    <tr>
      <th>total_bill_npr</th>
      <td>0.77</td>
      <td>0.35</td>
      <td>0.61</td>
      <td>-0.02</td>
      <td>1.00</td>
    </tr>
  </tbody>
</table>
</div>



To read it, find the row `nights` and the column `total_bill_npr`. The number is about 0.77, a strong positive link: more nights means a bigger bill, as you'd expect. `price_per_night_npr` and `guests` are also positively linked (about 0.63), because big groups book the expensive Family Cottage. `rating` is close to 0 with almost everything.

<div class="admonition danger" markdown="1">
<p class="admonition-title">Correlation is not causation</p>

In Kathmandu, umbrella sales and landslide news on TV both go up at the same time each year. Umbrellas don't cause landslides. Both are driven by a third thing, the monsoon.

A correlation only tells you that two things move together, not why. Before claiming one thing causes another, look for a hidden third factor (a **confounder**).

</div>

### Exercise

Which activity has the highest average rating? And which brings the highest average total bill?


```python
# Write your code below
# Hint: stays.groupby("activity")[[...]].mean()

```

<details markdown="1">
<summary>Show answer</summary>

```py
stays.groupby("activity")[["rating", "total_bill_npr"]].mean().round(1).sort_values("rating", ascending=False)
```

Look carefully: the differences between activities are very small. The honest answer is "no strong difference", not a story invented from tiny gaps.

</details>

## 8. Outliers: the strange values

An **outlier** is a value far away from the others. It could be a mistake (someone typed 70,000 instead of 7,000) or a real but rare event (a big family staying 6 nights in the cottage). The job in EDA is to find them and ask why, not to delete them automatically.

### The IQR rule

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: the SEE class line-up</p>

Line up 100 SEE students from the lowest to the highest marks. Q1 is the mark of the student standing at position 25, a quarter of the way along, and Q3 is the mark of the student at position 75. The **IQR** (interquartile range) is Q3 − Q1, the spread of the middle half of the class.

A student is an outlier if their mark is more than 1.5 × IQR below Q1 or above Q3. These limits are called the fences, and anyone outside them is unusual.

</div>


```python
# Step 1: find Q1, Q3 and the IQR for the total bill
q1 = stays["total_bill_npr"].quantile(0.25)
q3 = stays["total_bill_npr"].quantile(0.75)
iqr = q3 - q1
print("Q1:", q1, "| Q3:", q3, "| IQR:", iqr)
```

    Q1: 4900.0 | Q3: 12075.0 | IQR: 7175.0



```python
# Step 2: calculate the fences
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
print("Lower fence:", lower_fence, "NPR")
print("Upper fence:", upper_fence, "NPR")
```

    Lower fence: -5862.5 NPR
    Upper fence: 22837.5 NPR



```python
# Step 3: which bookings are outside the fences?
outliers = stays[(stays["total_bill_npr"] < lower_fence) | (stays["total_bill_npr"] > upper_fence)]
print("Number of outliers:", len(outliers))
outliers[["booking_id", "nights", "guests", "room_type", "total_bill_npr"]].head()
```

    Number of outliers: 33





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
      <th>booking_id</th>
      <th>nights</th>
      <th>guests</th>
      <th>room_type</th>
      <th>total_bill_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>35</th>
      <td>CH-2329</td>
      <td>4</td>
      <td>4</td>
      <td>Family Cottage</td>
      <td>25480.0</td>
    </tr>
    <tr>
      <th>113</th>
      <td>CH-2467</td>
      <td>4</td>
      <td>5</td>
      <td>Family Cottage</td>
      <td>25320.0</td>
    </tr>
    <tr>
      <th>114</th>
      <td>CH-2646</td>
      <td>4</td>
      <td>3</td>
      <td>Family Cottage</td>
      <td>28920.0</td>
    </tr>
    <tr>
      <th>124</th>
      <td>CH-2686</td>
      <td>5</td>
      <td>5</td>
      <td>Family Cottage</td>
      <td>39250.0</td>
    </tr>
    <tr>
      <th>136</th>
      <td>CH-2178</td>
      <td>4</td>
      <td>5</td>
      <td>Family Cottage</td>
      <td>29760.0</td>
    </tr>
  </tbody>
</table>
</div>



A **boxplot** draws this rule as a picture. The box is the middle half (Q1 to Q3), the line inside it is the median, the whiskers reach to the fences and the dots beyond them are outliers.


```python
plt.figure(figsize=(9, 3))
plt.boxplot(stays["total_bill_npr"], orientation="horizontal")
plt.title("Total bill per booking: the dots on the right are outliers")
plt.xlabel("Total bill (NPR)")
plt.yticks([])
plt.show()
```


    
![png](06_eda_files/06_eda_51_0.png)
    


The outliers are all big bills, and when we look at them they're mostly Family Cottage bookings of 3–6 nights (29 of the 33). These are real, valuable customers rather than typing mistakes, so we keep them.

<div class="admonition tip" markdown="1">
<p class="admonition-title">What to do with an outlier</p>

If it's a mistake (a rating of 45 instead of 4.5, a negative price), fix or remove it and write down what you did. If it's real but rare, keep it, mention it in your report and use the median rather than the mean. If you're not sure, ask the data owner, in this case the homestay manager.

</div>

## 9. Feature engineering: creating new, useful columns

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way</p>

A sahakari (cooperative) officer has each member's monthly income and monthly loan instalment. Neither number says much alone. Divide one by the other, though, and you get the share of income that goes to the loan, which is the number that actually predicts who will struggle to repay.

**Feature engineering** means creating new columns (features) from the ones you already have, so the hidden story becomes easy to see.

</div>


```python
# Feature 1: the month number (1 = January ... 12 = December)
stays["month"] = stays["check_in"].dt.month
stays[["check_in", "month"]].head(3)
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
      <th>check_in</th>
      <th>month</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-01-02</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2025-01-03</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2025-01-04</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Feature 2: the Nepali season, using a small helper function
def nepali_season(month):
    if month in [10, 11]:
        return "Dashain-Tihar"
    elif month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    else:
        return "Monsoon"   # June to September

stays["season"] = stays["month"].apply(nepali_season)
stays["season"].value_counts()
```




    season
    Monsoon          234
    Winter           177
    Spring           170
    Dashain-Tihar    119
    Name: count, dtype: int64




```python
# Feature 3: is it the Nepali weekend? (Friday and Saturday)
# dt.day_of_week gives Monday=0 ... Friday=4, Saturday=5, Sunday=6
stays["is_weekend"] = stays["check_in"].dt.day_of_week.isin([4, 5])
stays["is_weekend"].value_counts()
```




    is_weekend
    False    503
    True     197
    Name: count, dtype: int64




```python
# Feature 4: price per guest per night (fairer for comparing rooms)
stays["price_per_guest_npr"] = (stays["price_per_night_npr"] / stays["guests"]).round(0)
stays[["room_type", "guests", "price_per_night_npr", "price_per_guest_npr"]].head()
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
      <th>room_type</th>
      <th>guests</th>
      <th>price_per_night_npr</th>
      <th>price_per_guest_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Standard</td>
      <td>1</td>
      <td>2610.0</td>
      <td>2610.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Standard</td>
      <td>2</td>
      <td>2550.0</td>
      <td>1275.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Deluxe</td>
      <td>2</td>
      <td>4050.0</td>
      <td>2025.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Family Cottage</td>
      <td>4</td>
      <td>6420.0</td>
      <td>1605.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Standard</td>
      <td>1</td>
      <td>2580.0</td>
      <td>2580.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Feature 5: stay length band, using pd.cut to put nights into labelled buckets
stays["stay_length"] = pd.cut(stays["nights"], bins=[0, 1, 3, 6],
                              labels=["1 night", "2-3 nights", "4+ nights"])
stays["stay_length"].value_counts()
```




    stay_length
    2-3 nights    404
    1 night       204
    4+ nights      92
    Name: count, dtype: int64




```python
# Feature 6: domestic or international guest?
stays["is_domestic"] = stays["guest_origin"].isin(["Kathmandu Valley", "Other Nepal"])
stays["is_domestic"].value_counts()
```




    is_domestic
    True     518
    False    182
    Name: count, dtype: int64



<div class="admonition predict" markdown="1">
<p class="admonition-title">Before you run it</p>

In which season do you think the average price per night is highest? The Monsoon, when roads are muddy, or Dashain-Tihar, when everyone travels home and on holiday?

</div>


```python
# Now use the new features to ask better questions
stays.groupby("season")[["price_per_night_npr", "nights"]].mean().round(0).sort_values("price_per_night_npr")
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
      <th>price_per_night_npr</th>
      <th>nights</th>
    </tr>
    <tr>
      <th>season</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Monsoon</th>
      <td>3631.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>Winter</th>
      <td>4034.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>Spring</th>
      <td>4167.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>Dashain-Tihar</th>
      <td>4797.0</td>
      <td>2.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Do weekend arrivals stay longer?
stays.groupby("is_weekend")["nights"].mean().round(2)
```




    is_weekend
    False    2.18
    True     2.45
    Name: nights, dtype: float64




```python
# Monthly bookings: a quick bar chart using our new 'month' feature
monthly = stays.groupby("month").size()
plt.bar(monthly.index, monthly.values, color="#264653")
plt.title("Number of bookings per month in 2025")
plt.xlabel("Month (1 = January, 12 = December)")
plt.ylabel("Number of bookings")
plt.xticks(range(1, 13))
plt.show()
```


    
![png](06_eda_files/06_eda_63_0.png)
    


Bookings are spread fairly evenly across the months, so the difference in the owner's income between seasons comes mainly from price, not from the number of bookings.

### Exercise

Create a feature called `bill_per_guest_npr` = `total_bill_npr` divided by `guests`. Which room type gives the best value (lowest average bill per guest)?


```python
# Write your code below

```

<details markdown="1">
<summary>Show answer</summary>

```py
stays["bill_per_guest_npr"] = stays["total_bill_npr"] / stays["guests"]
stays.groupby("room_type")["bill_per_guest_npr"].mean().round(0).sort_values()
```

The Family Cottage is the most expensive room per night, but because 3–6 people share it, it's the cheapest per person (just below Standard, and far below Deluxe). The new feature shows something the raw price hid.

</details>

## 10. From numbers to insights

An **insight** is more than a number. It's a number, plus what it means, plus what someone could do about it.

| Weak | Stronger |
|---|---|
| "Mean price is NPR 4,061." | "Prices are about 30% lower in the Monsoon than in Dashain-Tihar, so the off-season needs special offers to earn well." |

### A template for writing insights

I'd suggest this sentence pattern for each insight:

> **What we found** (with a number) → **why it matters** → **what to do**.

### Worked example: five insights for the Chitlang homestay

1. **Facebook drives bookings.** About 36% of bookings come through Facebook, more than any other channel. → Social media is the main shop window. → Post strawberry-season photos and reply to messages quickly.
2. **Price follows the season.** The average price per night is about NPR 4,800 in Dashain-Tihar but only about NPR 3,600 in the Monsoon, roughly 30% lower. → The monsoon is the weak period. → Offer monsoon packages (e.g. "stay 2 nights, free Kulekhani boating").
3. **Weekend guests stay longer.** Guests who check in on Friday or Saturday stay longer on average than weekday guests. → Weekends are the most valuable time. → Promote 2-night weekend packages for Kathmandu families.
4. **Family Cottages are good value per person.** Although the most expensive per night, the cottage's bill per guest (about NPR 3,700) is as low as a Standard room's and far below a Deluxe room's (about NPR 6,500). → Groups get the best deal. → Market the cottage to office teams and family groups as "the budget choice".
5. **Data quality is good but not perfect.** 20 bookings (about 3%) have no rating, and big bills are real long stays, not errors. → Ratings may be a little biased toward guests who bother to rate. → Ask every guest for a rating at check-out (e.g. a QR code at the reception).

## Class activity: Case questions

<div class="admonition activity" markdown="1">
<p class="admonition-title">In class (20 minutes)</p>

1. Form groups of 3–4. Each group works with the homestay dataset.
2. I'll give each group one question, for example:
    - "Are Indian guests different from Kathmandu guests?"
    - "Is Wine Tasting worth promoting?"
    - "Do people who book on the website pay more?"
    - "Are long stays rated lower?"
3. You have 12 minutes to collect at least three pieces of evidence (numbers from `groupby`, `crosstab` or a quick chart).
4. Each group presents in one minute: the evidence, the conclusion, and one thing you're not sure about (a possible confounder).
5. The class votes for the most convincing answer, judged on clear evidence rather than the most exciting story.

</div>

## Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">Watch out for</p>

- Skipping profiling and jumping straight to charts. Check `shape`, `info()`, `nunique()` and missing values first.
- Reporting only the mean when the data is skewed. Report the median too.
- Deleting outliers automatically. Investigate first, because many of them are your best customers.
- Forgetting to convert dates. Text dates can't give you `.dt.month` or `.dt.day_of_week`.
- Using a Saturday-Sunday weekend. In Nepal the weekend is Friday-Saturday, so use `[4, 5]`, not `[5, 6]`.
- Claiming causation from correlation. Say "is linked to", not "causes".

</div>

## Check your understanding

**1.** In CRISP-DM, which phase is EDA part of?

<details markdown="1">
<summary>Show answer</summary>

Data Understanding (phase 2). Feature engineering belongs to the next phase, Data Preparation.

</details>

**2.** The mean salary in a company is NPR 90,000 but the median is NPR 35,000. What does that tell you?

<details markdown="1">
<summary>Show answer</summary>

A few people earn very high salaries and pull the mean up (the data is right-skewed). The median, NPR 35,000, better describes a typical employee.

</details>

**3.** Q1 = 4,000 and Q3 = 10,000. Above which value is a bill an outlier?

<details markdown="1">
<summary>Show answer</summary>

IQR = 10,000 − 4,000 = 6,000. Upper fence = 10,000 + 1.5 × 6,000 = 19,000 NPR.

</details>

**4.** Give one example of a derived feature for a momo shop dataset with a `date` column.

<details markdown="1">
<summary>Show answer</summary>

Any of: month, season, `is_weekend` (Friday/Saturday), `is_festival_month`, day of week, revenue per plate.

</details>

**5.** Correlation between tea sales and umbrella sales is 0.8. Should a tea shop start selling umbrellas to boost tea sales?

<details markdown="1">
<summary>Show answer</summary>

No. Both are probably driven by a third factor (rainy, cold weather). Correlation is not causation.

</details>

## Linking to the assignment: Project Work, Exploratory Data Analysis (10%)

Do a full EDA on your team's project dataset and submit a notebook plus a 1–2 page report in APA style. The checklist below follows the rubric:

- [ ] **Data profiling:** shape, types, `nunique()`, missing values, duplicates, date ranges. *(15%)*
- [ ] **Summary statistics** with plain-English explanations (mean vs median, spread, min/max). *(15%)*
- [ ] **Missing values and outliers:** count them, use the IQR rule or a boxplot, and explain what you decided to do and why. *(15%)*
- [ ] **At least 3 derived features** (e.g. month, season, weekend, ratio, band), each with a sentence on why it is useful. *(15%)*
- [ ] **Visualisations:** at least a histogram, a boxplot and a group comparison, each with a title and labelled axes with units. *(10%)*
- [ ] **Five key insights** using "found → why it matters → what to do". *(15%)*
- [ ] **Interpretation:** link the findings back to the business question. *(10%)*
- [ ] **Notebook quality, APA formatting and teamwork.** *(5%)*

<div class="admonition tip" markdown="1">
<p class="admonition-title">APA report outline (1–2 pages)</p>

1. **Title page:** title, team members, course (TECH 510), instructor, date.
2. **Introduction** (1 paragraph): the business question and the dataset (source, rows, columns).
3. **Method** (1 paragraph): the profiling, statistics, outlier rule and features you created.
4. **Results:** data-quality findings, then the five key insights, each with one supporting number or figure ("Figure 1. Distribution of total bills").
5. **Discussion** (1 paragraph): what the insights mean, limitations (e.g. missing ratings) and next steps.
6. **References** in APA 7th edition, for example: *Chitlang Homestay Association. (2025). Booking records 2025 [Data set].*

</div>

## Further reading

- Course Reader: Module 06, Data Understanding & Preparation (pp. 195–218), and Module 08, Feature Engineering (pp. 259–295).
- *Data Preparation for Machine Learning* (Jason Brownlee), the chapters on data cleaning and feature engineering.
- [Pandas: Essential basic functionality](https://pandas.pydata.org/docs/user_guide/basics.html) (describe, value_counts and friends).
- [CRISP-DM explained (Data Science Process Alliance)](https://www.datascience-pm.com/crisp-dm-2/).

## Vocabulary

| Word | Plain meaning |
|---|---|
| EDA | Exploratory Data Analysis: getting to know a dataset before using it |
| CRISP-DM | A 6-phase recipe for data projects |
| Data profiling | Making an "ID card" of the data: size, types, unique and missing values |
| Distribution | How often each value appears; how the values are spread out |
| Median | The middle value when everything is sorted |
| Skewed | Lopsided: a long tail on one side |
| Correlation | A number from −1 to +1 that shows if two columns move together |
| Confounder | A hidden third factor that causes two things to move together |
| Outlier | A value far away from the others |
| IQR | Q3 − Q1, the spread of the middle half of the data |
| Feature engineering | Creating new, more useful columns from existing ones |
| Insight | A finding + why it matters + what to do |
