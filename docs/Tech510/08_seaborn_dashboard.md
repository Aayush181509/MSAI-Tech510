# Session 2.3 — Seaborn & Building a Dashboard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/08_seaborn_dashboard.ipynb)

**Big idea:** Seaborn draws beautiful statistical charts in one line, straight from a tidy table. Put four of them together with a shared style and a clear title, and you have a dashboard a business owner can read over a cup of chiya.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- Use Seaborn **axes-level** and **figure-level** functions for statistical visualisation.
- Apply **tidy-data** principles (long vs wide tables, `melt`), **themes** and **colour-blind-friendly palettes**.
- Assemble a small **multi-chart dashboard** with a consistent style, a main title and a caption.

</div>

🧭 **Where we are:** Last session (2.2) you built charts by hand with Matplotlib. Today Seaborn does much of the hard work for you, and we finish by building a 2×2 dashboard. Next session (2.4) you present your mid-project progress.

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

# Charting toolboxes: Matplotlib (the engine) and Seaborn (the tailor), nicknamed sns
import matplotlib.pyplot as plt
import seaborn as sns
print("Ready! Seaborn version:", sns.__version__)
```

    Ready! Seaborn version: 0.13.2



```python
# Load the homestay data and add a few features from Session 2.1
stays = load_data("chitlang_homestay.csv")
stays["check_in"] = pd.to_datetime(stays["check_in"])
stays["month"] = stays["check_in"].dt.month

def nepali_season(month):
    if month in [10, 11]:
        return "Dashain-Tihar"
    elif month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    else:
        return "Monsoon"

stays["season"] = stays["month"].apply(nepali_season)
stays["is_weekend"] = stays["check_in"].dt.day_of_week.isin([4, 5])   # Friday, Saturday
stays.head(3)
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
      <th>month</th>
      <th>season</th>
      <th>is_weekend</th>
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
      <td>1</td>
      <td>Winter</td>
      <td>False</td>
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
      <td>1</td>
      <td>Winter</td>
      <td>True</td>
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
      <td>1</td>
      <td>Winter</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>




```python
# The momo shop data, for the time-trend chart later
momo = load_data("momo_shop_sales.csv")
momo["date"] = pd.to_datetime(momo["date"])
```

## 1. What is Seaborn?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: Matplotlib with a good tailor</p>

Matplotlib is like buying **plain cloth** at Asan bazaar. You can make anything, but you must measure, cut and stitch every piece yourself.

Seaborn is like taking that cloth to a **good tailor** in New Road. You say "a daura suruwal, please", and it comes back well-fitted, with matching colours and neat stitching. Under the hood it is still the same cloth (Matplotlib), so you can always make small alterations with the usual `ax.set_title(...)`.

</div>


```python
# Set a theme ONCE at the top. Every chart after this gets the same clean look.
sns.set_theme(style="whitegrid", palette="colorblind", font_scale=1.0)
```

- `style="whitegrid"`: a white background with light grid lines. Other options: `"white"`, `"ticks"`, `"darkgrid"`.
- `palette="colorblind"`: colours that people with colour blindness (about 1 in 12 men) can still tell apart.


```python
# Peek at the colours in the colour-blind-friendly palette
sns.palplot(sns.color_palette("colorblind"))
plt.title("The 'colorblind' palette: safe for every viewer")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_8_0.png)
    


**Takeaway:** these ten colours stay distinguishable even for colour-blind viewers, so we use them for every chart in this session.

## 2. Tidy (long) vs wide data

Seaborn loves **tidy** data. A table is tidy when:

1. Each **row** is one observation (one booking, one day of sales).
2. Each **column** is one variable (date, momo type, plates).
3. Each **cell** holds one value.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: two ways to write a khata</p>

A momo shop owner can write sales in two ways:

- **Wide:** one row per day, one column per momo type (`Buff`, `Chicken`, `Veg`, `Jhol`). Nice for humans to read, like an Excel report.
- **Long (tidy):** one row per day **and** momo type, with a single `plates` column. Longer, but every row is one fact. This is what Seaborn wants.

`melt` converts wide → long, like "melting" the wide columns down into rows.

</div>


```python
# A WIDE table: monthly plates, one column per momo type
wide = momo.pivot_table(index=momo["date"].dt.month, columns="momo_type",
                        values="plates_sold", aggfunc="sum")
wide.index.name = "month"
wide.head(3)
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
      <th>momo_type</th>
      <th>Buff</th>
      <th>Chicken</th>
      <th>Jhol</th>
      <th>Veg</th>
    </tr>
    <tr>
      <th>month</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>4396</td>
      <td>3564</td>
      <td>3561</td>
      <td>2512</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3948</td>
      <td>3064</td>
      <td>3095</td>
      <td>2266</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4446</td>
      <td>3261</td>
      <td>3304</td>
      <td>2327</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Melt it into a LONG (tidy) table
long = wide.reset_index().melt(id_vars="month", var_name="momo_type", value_name="plates")
long.head(6)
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
      <th>momo_type</th>
      <th>plates</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>Buff</td>
      <td>4396</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>Buff</td>
      <td>3948</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>Buff</td>
      <td>4446</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>Buff</td>
      <td>3929</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>Buff</td>
      <td>4049</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>Buff</td>
      <td>3845</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

The wide table has 12 rows and 4 momo columns. How many rows will the long table have?

</div>


```python
print("Wide shape:", wide.shape)
print("Long shape:", long.shape)
```

    Wide shape: (12, 4)
    Long shape: (48, 3)


12 months × 4 momo types = **48 rows**. Now one line of Seaborn can draw all four momo types, coloured automatically, using `hue`:


```python
fig, ax = plt.subplots(figsize=(9, 5))
sns.lineplot(data=long, x="month", y="plates", hue="momo_type", marker="o", ax=ax)
ax.set_title("Buff momo leads all year; jhol swings the most with the weather")
ax.set_xlabel("Month (1 = January)")
ax.set_ylabel("Plates sold per month")
ax.set_xticks(range(1, 13))
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_16_0.png)
    


**Takeaway:** Buff is the top seller every month, while Jhol rises and falls the most, from high in winter to low in summer.

## 3. Axes-level vs figure-level functions

Seaborn has two families of functions. This sounds technical, but the idea is simple.

| | Axes-level | Figure-level |
|---|---|---|
| Analogy | One painting you hang wherever you want | A ready-made gallery wall with several frames |
| Draws on | **One** `ax` you give it (`ax=ax`) | Its **own** whole figure, maybe several panels |
| Examples | `histplot`, `boxplot`, `violinplot`, `barplot`, `scatterplot`, `lineplot`, `countplot`, `heatmap` | `displot`, `catplot`, `relplot`, `pairplot` |
| Use it for | **Dashboards** (you control the layout) | Quick comparisons split into panels with `col=` |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 The family pairs</p>

- `displot` (figure) ↔ `histplot`, `kdeplot` (axes): **distributions**
- `catplot` (figure) ↔ `boxplot`, `violinplot`, `barplot`, `countplot` (axes): **categories**
- `relplot` (figure) ↔ `scatterplot`, `lineplot` (axes): **relationships**

</div>

## 4. Distributions: histplot with a KDE curve


```python
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(data=stays, x="total_bill_npr", bins=30, kde=True, ax=ax)
ax.set_title("Most bills are under NPR 12,000, with a long tail of big stays")
ax.set_xlabel("Total bill (NPR)")
ax.set_ylabel("Number of bookings")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_20_0.png)
    


**Takeaway:** the bills are right-skewed. The smooth **KDE** line (Kernel Density Estimate, a "smoothed histogram") shows the overall shape without the jagged bars.

Now the **figure-level** cousin, `displot`, which can split the chart into panels with `col=`:


```python
g = sns.displot(data=stays, x="price_per_night_npr", col="room_type", bins=15, height=3.5, aspect=0.9)
g.set_axis_labels("Price per night (NPR)", "Number of bookings")
g.set_titles("{col_name}")
g.figure.suptitle("Each room type has its own price range", y=1.05)
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_22_0.png)
    


**Takeaway:** the three room types barely overlap in price: Standard is cheapest, Family Cottage most expensive.

## 5. Categories: boxplot, violinplot, countplot, barplot

### Boxplot and violinplot


```python
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=stays, x="room_type", y="price_per_night_npr", hue="room_type", legend=False, ax=ax)
ax.set_title("Family Cottages cost more than twice as much as Standard rooms")
ax.set_xlabel("Room type")
ax.set_ylabel("Price per night (NPR)")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_25_0.png)
    


**Takeaway:** the median Family Cottage price is above NPR 6,000, about twice the Standard room's median.

A **violin plot** is a boxplot that also shows the **shape** of the data. The wider the violin, the more bookings sit at that value, a bit like a dhaka topi that bulges where the head is widest.


```python
fig, ax = plt.subplots(figsize=(9, 5))
sns.violinplot(data=stays, x="room_type", y="rating", hue="room_type", legend=False, ax=ax)
ax.set_title("Guest ratings look similar for every room type")
ax.set_xlabel("Room type")
ax.set_ylabel("Guest rating (stars, 1–5)")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_27_0.png)
    


**Takeaway:** all three violins are centred around 4.2 stars, so room type does not change how happy guests are.

### Countplot

`countplot` counts rows for you, so there is no need for `value_counts()` first.


```python
order = stays["booking_channel"].value_counts().index     # biggest first

fig, ax = plt.subplots(figsize=(9, 5))
sns.countplot(data=stays, y="booking_channel", order=order, color="#0173b2", ax=ax)
ax.set_title("Facebook is the top booking channel")
ax.set_xlabel("Number of bookings")
ax.set_ylabel("Booking channel")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_29_0.png)
    


**Takeaway:** compare this with Session 2.2, where we needed `value_counts()`, `sort_values()` and `barh`. Seaborn does it in one line.

### Barplot with hue

`barplot` shows the **average** of a number for each group. The thin black line on each bar is the **confidence interval**: roughly, "the true average is probably somewhere in this range". A long line means we are less sure.


```python
season_order = ["Winter", "Spring", "Monsoon", "Dashain-Tihar"]

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=stays, x="season", y="price_per_night_npr", hue="room_type",
            order=season_order, ax=ax)
ax.set_title("Every room type is cheapest in the monsoon")
ax.set_xlabel("Season")
ax.set_ylabel("Average price per night (NPR)")
ax.legend(title="Room type", bbox_to_anchor=(1.01, 1), loc="upper left")   # legend outside the bars
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_31_0.png)
    


**Takeaway:** for every room type, monsoon prices are the lowest and Dashain-Tihar prices the highest.

### ✍️ Your turn

Make a `boxplot` of `nights` (y) by `is_weekend` (x). Do weekend (Friday/Saturday) arrivals stay longer? Add a title and labels.


```python
# ✍️ Write your code below

```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=stays, x="is_weekend", y="nights", ax=ax)
ax.set_title("Weekend arrivals stay a little longer")
ax.set_xlabel("Checked in on Friday or Saturday?")
ax.set_ylabel("Nights stayed")
plt.show()
```

The weekend box sits slightly higher: weekend guests stay about 2.5 nights on average versus 2.2 on weekdays.

</details>

## 6. Relationships: scatterplot and relplot


```python
fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=stays, x="guests", y="price_per_night_npr", hue="room_type", alpha=0.7, ax=ax)
ax.set_title("Bigger groups book bigger (and pricier) rooms")
ax.set_xlabel("Number of guests")
ax.set_ylabel("Price per night (NPR)")
ax.legend(title="Room type")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_36_0.png)
    


**Takeaway:** groups of 3 or more appear in the Family Cottage colour at the top, which explains why `guests` and price are correlated.


```python
# The figure-level cousin: one panel per guest origin
g = sns.relplot(data=stays, x="nights", y="total_bill_npr", hue="room_type",
                col="guest_origin", col_wrap=2, height=3, aspect=1.3, alpha=0.6)
g.set_axis_labels("Nights stayed", "Total bill (NPR)")
g.set_titles("{col_name}")
g.figure.suptitle("The bill grows with nights for every kind of guest", y=1.03)
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_38_0.png)
    


**Takeaway:** the pattern is the same in all four panels, so guest origin does not change how the bill grows with nights.

## 7. Heatmap: reading a correlation table in colour

In Session 2.1, the correlation table was a wall of numbers. A **heatmap** paints each number as a colour, like a weather map of Nepal where hot districts are red and cold ones blue.


```python
numbers = stays[["nights", "guests", "price_per_night_npr", "rating", "total_bill_npr"]]
corr = numbers.corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("How strongly do the homestay numbers move together?")
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_41_0.png)
    


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 How to read a correlation heatmap</p>

1. Each square is the correlation between its **row** and its **column** (from −1 to +1).
2. **Deep red** = strong positive (they rise together). **Deep blue** = strong negative. **Pale** = little or no link.
3. The diagonal is always 1.00 (every column matches itself perfectly). Ignore it.
4. The top-right half is a mirror of the bottom-left half, so you only need to read one half.
5. `annot=True` writes the number in each square, so nobody has to guess the colour.

</div>

**Takeaway:** `nights` and `total_bill_npr` (0.77) and `guests` and price (0.63) are the strongest links; `rating` is pale everywhere, so none of these numbers explains guest happiness.

## 8. Pairplot: every relationship at once

A **pairplot** draws a scatter plot for every pair of number columns, plus a distribution on the diagonal. It is a quick "family photo" of the whole dataset.


```python
g = sns.pairplot(stays[["nights", "guests", "price_per_night_npr", "room_type"]],
                 hue="room_type", height=2.3, plot_kws={"alpha": 0.5})
g.figure.suptitle("Pairplot: guests and price separate the room types clearly", y=1.03)
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_44_0.png)
    


**Takeaway:** the room-type colours separate cleanly in the `guests` vs price panels, but mix completely along `nights`. Room type tells you about price and group size, not about length of stay.

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Keep pairplots small</p>

A pairplot with 10 columns draws 100 charts and becomes slow and unreadable. Pick 3–4 columns that matter.

</div>

## 9. Building a 2×2 dashboard

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the microbus dashboard</p>

A microbus driver on the Thankot road does not read a 50-page report while driving. He glances at a **dashboard**: speed, fuel, temperature, warning lights. Four small gauges, one look, instant decision.

A data dashboard does the same for a business owner: **a few charts, one consistent style, one big title, one caption**.

</div>

Our dashboard recreates **2 Matplotlib charts from Session 2.2** in Seaborn (the momo trend line and bookings by channel) and adds **2 statistical plots** (a boxplot and a correlation heatmap).


```python
# Prepare the data for the trend panel (monthly momo plates, as in Session 2.2)
monthly = momo.groupby("date")["plates_sold"].sum().resample("MS").sum().reset_index()
monthly["month"] = monthly["date"].dt.strftime("%b")      # Jan, Feb, ...
monthly.head(3)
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
      <th>date</th>
      <th>plates_sold</th>
      <th>month</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-01-01</td>
      <td>14033</td>
      <td>Jan</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2025-02-01</td>
      <td>12373</td>
      <td>Feb</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2025-03-01</td>
      <td>13338</td>
      <td>Mar</td>
    </tr>
  </tbody>
</table>
</div>




```python
sns.set_theme(style="whitegrid", palette="colorblind")      # one theme for every panel
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel 1 (recreated from 2.2): trend
sns.lineplot(data=monthly, x="month", y="plates_sold", marker="o", sort=False, ax=axes[0, 0])
axes[0, 0].set_title("1. Momo sales peak in November (Tihar)")
axes[0, 0].set_xlabel("Month of 2025")
axes[0, 0].set_ylabel("Plates sold per month")

# Panel 2 (recreated from 2.2): comparison
sns.countplot(data=stays, y="booking_channel", order=order, color="#0173b2", ax=axes[0, 1])
axes[0, 1].set_title("2. Facebook brings the most bookings")
axes[0, 1].set_xlabel("Number of bookings")
axes[0, 1].set_ylabel("")

# Panel 3 (statistical): boxplot
sns.boxplot(data=stays, x="season", y="price_per_night_npr", order=season_order,
            hue="season", legend=False, ax=axes[1, 0])
axes[1, 0].set_title("3. Monsoon is the cheapest season")
axes[1, 0].set_xlabel("Season")
axes[1, 0].set_ylabel("Price per night (NPR)")

# Panel 4 (statistical): heatmap
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1, 1])
axes[1, 1].set_title("4. Bill depends on nights; nothing predicts rating")

fig.suptitle("Chitlang Business Dashboard, 2025", fontsize=18, fontweight="bold")
fig.text(0.5, -0.01, "Caption: Sales and prices rise in the festival season and fall in the monsoon. "
         "Facebook is the key booking channel. Data: synthetic course datasets.",
         ha="center", fontsize=11, style="italic")
fig.tight_layout()
plt.show()
```


    
![png](08_seaborn_dashboard_files/08_seaborn_dashboard_48_0.png)
    


**Takeaway:** in one glance the owner sees the busy season, the key marketing channel, the weak season for prices, and that ratings are not explained by price or stay length.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Dashboard design checklist</p>

- **One theme** (`set_theme`) and **one palette** for all panels.
- **Number the panels** and give each a title that states its finding.
- A big **suptitle** saying what the dashboard is about, and a **caption** with the main message and the data source.
- **Left-to-right, top-to-bottom story:** put the most important chart top-left.
- Save it with `fig.savefig("dashboard.png", dpi=200, bbox_inches="tight")`.

</div>

### ✍️ Your turn

Replace panel 4 with a `violinplot` of `rating` by `guest_origin`. Does the dashboard story change?


```python
# ✍️ Write your code below
# Hint: copy the dashboard cell and change only the Panel 4 lines

```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
sns.violinplot(data=stays, x="guest_origin", y="rating", hue="guest_origin", legend=False, ax=axes[1, 1])
axes[1, 1].set_title("4. Every guest group rates about 4.2 stars")
axes[1, 1].set_xlabel("Guest origin")
axes[1, 1].set_ylabel("Rating (stars)")
axes[1, 1].tick_params(axis="x", rotation=15)
```

The story stays the same: guest satisfaction is similar everywhere, so the dashboard's message is about season and channel, not rating.

</details>

## 🎲 Class activity: "Dashboard gallery walk"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (20 minutes)</p>

1. In teams of 3, sketch a 2×2 dashboard **on paper** (A3 or chart paper) for one audience: the homestay owner, the Chitlang tourism committee, or a Facebook marketing agency.
2. For each panel write: the question, the chart type and the title that states the finding.
3. Stick the posters on the wall. Everyone walks around with 3 sticky dots and votes for the **clearest** dashboard (not the prettiest).
4. The winning team explains its design choices in 1 minute. Then build it in Seaborn as homework.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Passing a figure-level function into a dashboard.** `displot`, `catplot` and `relplot` make their **own** figure and ignore `ax=`. In a dashboard use axes-level functions (`histplot`, `boxplot`, ...).
- **Forgetting `ax=axes[r, c]`.** Without it, every chart lands on the last panel.
- **Wide data with `hue`.** If Seaborn complains it cannot find a column, you probably need `melt` first.
- **Red-green palettes.** Use `"colorblind"` or `"viridis"` so everyone can read your chart.
- **Heatmaps without `annot=True`.** Readers cannot guess numbers from colour alone.

</div>

## ✅ Quick quiz

**1.** What is the difference between `histplot` and `displot`?

<details markdown="1">
<summary>👀 Answer</summary>

`histplot` is **axes-level**: it draws on one `ax`, so it fits in a dashboard. `displot` is **figure-level**: it creates its own figure and can split into panels with `col=`.

</details>

**2.** A table has columns `date, Buff, Chicken, Veg, Jhol`. Is it tidy? What would you do?

<details markdown="1">
<summary>👀 Answer</summary>

No, it is **wide**. Use `melt(id_vars="date", var_name="momo_type", value_name="plates")` to make it long (tidy).

</details>

**3.** In a heatmap a square shows −0.70 in deep blue. What does it mean?

<details markdown="1">
<summary>👀 Answer</summary>

A **strong negative** relationship: when one goes up, the other tends to go down (like temperature and jhol momo sales).

</details>

**4.** Name two things that make a dashboard "consistent".

<details markdown="1">
<summary>👀 Answer</summary>

Any two of: one theme, one palette, the same fonts, numbered panels with finding-style titles, a shared suptitle and caption, the same units style.

</details>

## 📝 Assignment connection: Seaborn Dashboard Visualization (5%)

**Recreate 2** of your Matplotlib visualisations in Seaborn and add **2 statistical plots** (heatmap, boxplot, histogram or violin), all integrated into **one consistent dashboard**. Submit the notebook plus a **1–2 page APA report**. Use this checklist, which follows the rubric:

- [ ] **Recreation:** 2 charts from your Matplotlib assignment redrawn with Seaborn (show the old and new versions side by side). *(15%)*
- [ ] **Statistical plots:** 2 of heatmap / boxplot / histogram / violin, correctly read and explained. *(15%)*
- [ ] **Dashboard design:** a grid layout, one theme, one colour-blind-friendly palette, numbered panels, suptitle and caption. *(20%)*
- [ ] **Quality:** labelled axes with units, no overlaps (`tight_layout`), readable fonts, saved as a PNG. *(15%)*
- [ ] **Insights:** one takeaway per panel, plus the overall story. *(15%)*
- [ ] **APA report:** figure numbers, titles, notes and references. *(10%)*
- [ ] **Teamwork:** who did what, written in the report. *(10%)*

## 📚 Go further

- Course Reader: **Module 05 – Seaborn** (pp. 142–180).
- [Seaborn official tutorial](https://seaborn.pydata.org/tutorial.html), especially "Overview of seaborn plotting functions".
- [Seaborn example gallery](https://seaborn.pydata.org/examples/index.html): find a chart you like and copy its code.
- [Tidy data in Pandas (melt and pivot)](https://pandas.pydata.org/docs/user_guide/reshaping.html).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Seaborn | A library built on Matplotlib for quick, good-looking statistical charts |
| Theme | A shared style (background, grid, fonts) applied to all charts |
| Palette | A set of colours used for the groups in a chart |
| Tidy (long) data | One row per observation, one column per variable |
| Wide data | One row per item, with many similar columns side by side |
| melt | Turn wide data into long (tidy) data |
| hue | Colour the marks by a category column |
| Axes-level function | Draws one chart on an `ax` you choose |
| Figure-level function | Creates its own whole figure, possibly with several panels |
| KDE | A smooth curve showing the shape of a distribution |
| Violin plot | A boxplot that also shows the shape of the data |
| Heatmap | A table of numbers painted as colours |
| Dashboard | Several related charts arranged together to tell one story |
