# Session 2.2 — Data Visualization with Matplotlib

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/07_matplotlib.ipynb)

**Big idea:** A good chart answers one question at a glance. Matplotlib is Python's paintbrush: you choose the right kind of chart for your message, draw it, and then label and tidy it until a busy manager understands it in five seconds.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- Explain Matplotlib's **Figure / Axes** architecture and **select the right chart** for the message.
- Build **line, bar and distribution charts** (and a scatter plot) from real-world data.
- **Annotate and format** charts for a professional audience: titles, units, thousands separators, clean design and purposeful colour.

</div>

🧭 **Where we are:** Last session (2.1) you explored the homestay data with numbers and quick charts. Today you learn to make those charts **properly**. Next session (2.3) we use Seaborn, a stylish helper built on top of Matplotlib, and build a small dashboard.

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

# Today's main tool: Matplotlib's pyplot module, nicknamed plt
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter   # helps print 10,000 instead of 10000
print("Ready!")
```

    Ready!



```python
# Load the two datasets we will draw today
momo = load_data("momo_shop_sales.csv")
momo["date"] = pd.to_datetime(momo["date"])          # text -> real dates

stays = load_data("chitlang_homestay.csv")
stays["check_in"] = pd.to_datetime(stays["check_in"])

momo.head(3)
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
      <th>weekday</th>
      <th>momo_type</th>
      <th>plates_sold</th>
      <th>price_npr</th>
      <th>temperature_c</th>
      <th>is_festival</th>
      <th>is_weekend</th>
      <th>revenue_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-01-01</td>
      <td>Wednesday</td>
      <td>Buff</td>
      <td>136</td>
      <td>160</td>
      <td>4.8</td>
      <td>False</td>
      <td>False</td>
      <td>21760</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2025-01-02</td>
      <td>Thursday</td>
      <td>Buff</td>
      <td>133</td>
      <td>160</td>
      <td>10.3</td>
      <td>False</td>
      <td>False</td>
      <td>21280</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2025-01-03</td>
      <td>Friday</td>
      <td>Buff</td>
      <td>152</td>
      <td>160</td>
      <td>6.0</td>
      <td>False</td>
      <td>True</td>
      <td>24320</td>
    </tr>
  </tbody>
</table>
</div>



`momo_shop_sales.csv` has one row per **day** and **momo type** (Buff, Chicken, Veg, Jhol) for a momo shop in 2025, with plates sold, price, the day's temperature and whether it was a festival day or a weekend.

## 1. Figure and Axes: the wall and the paintings

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the thangka scroll</p>

Picture a big **thangka scroll** hanging in a monastery. The scroll itself is the **Figure**: the whole canvas, with a size and a background. On that scroll the artist can paint **one** big picture or **several** small panels side by side. Each panel is an **Axes**: a single chart with its own x-axis, y-axis, title and data.

- `fig` = the whole canvas (the scroll, or the wall).
- `ax` = one painting on it (one chart).
- `plt.subplots(1, 2)` = "give me a scroll with **1 row and 2 panels**".

</div>


```python
# The professional way to start any chart: ask for a Figure and an Axes
fig, ax = plt.subplots(figsize=(9, 5))     # figsize = (width, height) in inches

ax.plot([1, 2, 3, 4], [10, 30, 20, 40])    # draw on the Axes
ax.set_title("My first chart: an empty painting with one line")
ax.set_xlabel("Day number")
ax.set_ylabel("Plates sold")
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_6_0.png)
    


**Takeaway:** every chart we make today follows the same recipe: **create** `fig, ax` → **draw** on `ax` → **label** `ax` → `plt.show()`.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Two styles you will see on the internet</p>

- `plt.plot(...)`, `plt.title(...)`: the quick style. Fine for a fast look (we used it in Session 2.1).
- `fig, ax = plt.subplots()` then `ax.plot(...)`, `ax.set_title(...)`: the **professional** style. It works for one chart or twenty, so we use it from now on.

</div>

## 2. Which chart should I use?

Before drawing anything, ask: **"What is my message?"** Then choose the chart.

| Your message is about... | Example question | Best chart | Matplotlib |
|---|---|---|---|
| **Comparing** categories | Which booking channel brings the most guests? | Bar (horizontal if labels are long) | `ax.bar`, `ax.barh` |
| A **trend over time** | Are momo sales rising before Dashain? | Line | `ax.plot` |
| A **distribution** | What price do most guests pay? | Histogram or boxplot | `ax.hist`, `ax.boxplot` |
| A **relationship** | Do cold days sell more jhol momo? | Scatter | `ax.scatter` |
| **Part of a whole** | What share of revenue is each momo type, month by month? | Stacked bar | `ax.bar(..., bottom=...)` |

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ What about pie charts?</p>

Mostly avoid them. Human eyes are bad at comparing angles: is a slice 23% or 27%? Nobody can tell. A sorted bar chart shows the same information more clearly. A pie is only acceptable for 2–3 slices where one clearly dominates.

</div>

## 3. Line chart: a trend over time

**Question:** How did momo sales change across 2025?


```python
# Step 1: total plates per day (add up the 4 momo types)
daily = momo.groupby("date")["plates_sold"].sum()
daily.head()
```




    date
    2025-01-01    416
    2025-01-02    416
    2025-01-03    537
    2025-01-04    527
    2025-01-05    437
    Name: plates_sold, dtype: int64



Daily numbers jump around a lot (weekends, weather). To see the big trend, we **resample** by month, which is like adding up each month's page in the khata.


```python
# Step 2: resample to monthly totals ("MS" = Month Start)
monthly = daily.resample("MS").sum()
monthly.head()
```




    date
    2025-01-01    14033
    2025-02-01    12373
    2025-03-01    13338
    2025-04-01    11824
    2025-05-01    11667
    Freq: MS, Name: plates_sold, dtype: int64



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

Which month do you think sold the most momo? Think about the cold weather and the festival season.

</div>


```python
# Step 3: draw it
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(monthly.index, monthly.values, marker="o", color="#c1121f", linewidth=2)

ax.set_title("Momo sales peak in the Dashain-Tihar season and winter (2025)")
ax.set_xlabel("Month")
ax.set_ylabel("Plates sold per month")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))   # 14,000 not 14000
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_14_0.png)
    


**Takeaway:** sales dip in the hot monsoon months (June–September) and climb to the year's highest point in November, when Tihar and the cold arrive together.

### Adding an annotation

An **annotation** is an arrow plus a short note that points the reader to the important spot, like a teacher circling the answer in red pen.


```python
peak_month = monthly.idxmax()     # the date with the highest value
peak_value = monthly.max()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(monthly.index, monthly.values, marker="o", color="#c1121f", linewidth=2)
ax.annotate("Tihar peak:\n" + f"{peak_value:,.0f} plates",
            xy=(peak_month, peak_value),                       # the point the arrow touches
            xytext=(pd.Timestamp("2025-07-01"), peak_value - 500),  # where the text sits
            arrowprops=dict(arrowstyle="->", color="black"))
ax.set_title("Momo sales peak in November (Tihar)")
ax.set_xlabel("Month")
ax.set_ylabel("Plates sold per month")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_16_0.png)
    


**Takeaway:** the arrow makes the reader's eye land on November straight away. The owner should order extra flour and meat before Tihar.

### ✍️ Your turn

Draw a monthly line chart for **Jhol momo only**. Hint: filter `momo[momo["momo_type"] == "Jhol"]` first, then group by date and resample. Which months are best for jhol?


```python
# ✍️ Write your code below

```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
jhol = momo[momo["momo_type"] == "Jhol"]
jhol_monthly = jhol.groupby("date")["plates_sold"].sum().resample("MS").sum()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(jhol_monthly.index, jhol_monthly.values, marker="o", color="#bc6c25")
ax.set_title("Jhol momo sells best in the cold months")
ax.set_xlabel("Month")
ax.set_ylabel("Plates sold per month")
plt.show()
```

Jhol momo (hot soup!) sells best in December–January and worst in the warm summer months.

</details>

## 4. Bar chart: comparing categories

**Question:** Which booking channel brings the most homestay bookings?


```python
channel_counts = stays["booking_channel"].value_counts().sort_values()   # smallest first
channel_counts
```




    booking_channel
    Walk-in            101
    Booking Website    135
    Phone              209
    Facebook           255
    Name: count, dtype: int64




```python
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(channel_counts.index, channel_counts.values, color="#457b9d")   # barh = horizontal

ax.set_title("Facebook brings the most homestay bookings (2025)")
ax.set_xlabel("Number of bookings")
ax.set_ylabel("Booking channel")
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_22_0.png)
    


**Takeaway:** Facebook is the number one channel, ahead of phone calls. Walk-ins are the smallest group.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Why horizontal and sorted?</p>

- **Horizontal** bars give long labels like "Booking Website" room to breathe, so you never need to tilt your head.
- **Sorting** means the reader sees the ranking instantly, like a SEE merit list printed from first to last.

</div>

### Colour with purpose

Use **one** highlight colour to point at the bar you are talking about, and grey for the rest.


```python
# Grey for everything, a strong colour only for Facebook
colours = ["#e76f51" if name == "Facebook" else "#bbbbbb" for name in channel_counts.index]

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(channel_counts.index, channel_counts.values, color=colours)
ax.set_title("Facebook brings more than 1 in 3 bookings")
ax.set_xlabel("Number of bookings")
ax.set_ylabel("Booking channel")

# Write the number at the end of each bar, then remove the box lines we don't need
for i, value in enumerate(channel_counts.values):
    ax.text(value + 3, i, str(value), va="center")
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_24_0.png)
    


**Takeaway:** the orange bar shouts "Facebook!" and the grey bars quietly provide context.

## 5. Histogram: a distribution

**Question:** What price per night do most guests pay?


```python
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(stays["price_per_night_npr"], bins=25, color="#2a9d8f", edgecolor="white")

median_price = stays["price_per_night_npr"].median()
ax.axvline(median_price, color="black", linestyle="--")          # a vertical reference line
ax.text(median_price + 100, 110, f"Median: NPR {median_price:,.0f}")

ax.set_title("Half of all bookings pay less than NPR 3,415 per night")
ax.set_xlabel("Price per night (NPR)")
ax.set_ylabel("Number of bookings")
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_27_0.png)
    


**Takeaway:** the cheap Standard rooms dominate; a long tail of pricier Deluxe and Family Cottage bookings stretches out to NPR 8,700.

## 6. Scatter plot: a relationship

**Question:** Do cold days really sell more **jhol momo**?


```python
jhol = momo[momo["momo_type"] == "Jhol"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(jhol["temperature_c"], jhol["plates_sold"], alpha=0.5, color="#bc6c25")
ax.set_title("Colder days sell more jhol momo")
ax.set_xlabel("Temperature (°C)")
ax.set_ylabel("Jhol momo plates sold per day")
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_30_0.png)
    


**Takeaway:** the cloud of dots slopes **downwards**: the colder the day, the more jhol momo sold (correlation about −0.67).

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Why alpha=0.5?</p>

`alpha` controls transparency (0 = invisible, 1 = solid). With 365 dots, many sit on top of each other. Half-transparent dots show where they crowd together, like seeing how many people are packed into a microbus through tinted glass.

</div>

## 7. Subplots: several charts on one scroll


```python
fig, axes = plt.subplots(2, 2, figsize=(11, 8))   # 2 rows x 2 columns = 4 panels

axes[0, 0].plot(monthly.index, monthly.values, color="#c1121f")
axes[0, 0].set_title("Trend: momo plates per month")
axes[0, 0].set_ylabel("Plates")
axes[0, 0].tick_params(axis="x", rotation=45)

axes[0, 1].barh(channel_counts.index, channel_counts.values, color="#457b9d")
axes[0, 1].set_title("Comparison: bookings by channel")
axes[0, 1].set_xlabel("Bookings")

axes[1, 0].hist(stays["price_per_night_npr"], bins=20, color="#2a9d8f", edgecolor="white")
axes[1, 0].set_title("Distribution: price per night")
axes[1, 0].set_xlabel("NPR per night")
axes[1, 0].set_ylabel("Bookings")

axes[1, 1].scatter(jhol["temperature_c"], jhol["plates_sold"], alpha=0.4, color="#bc6c25")
axes[1, 1].set_title("Relationship: temperature vs jhol")
axes[1, 1].set_xlabel("Temperature (°C)")
axes[1, 1].set_ylabel("Plates per day")

fig.suptitle("Four perspectives on Chitlang's food and stay business", fontsize=14)
fig.tight_layout()       # stops the panels from overlapping
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_33_0.png)
    


**Takeaway:** one figure, four different questions answered: trend, comparison, distribution and relationship. This is exactly the mix your assignment asks for.

## 8. Before and after: a chart makeover

Here is a chart a busy student might make at midnight before the deadline.


```python
# ❌ The BAD chart
revenue = momo.groupby("momo_type")["revenue_npr"].sum()

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(revenue.index, revenue.values, color=["red", "lime", "blue", "magenta"])
ax.grid(True, color="black", linewidth=1)
ax.set_ylim(3_000_000, 8_500_000)       # y-axis does not start at zero!
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_36_0.png)
    


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 What's wrong?</p>

Find at least **five** problems before opening the answer.

</div>

<details markdown="1">
<summary>👀 Show answer</summary>

1. **No title**, so we don't know what the chart says.
2. **No axis labels or units**: revenue in NPR? In lakhs? Per day?
3. **Y-axis starts at 3 million**, which makes Veg look almost zero. That exaggerates differences and misleads the reader.
4. **Rainbow colours** with no meaning; they distract.
5. **Heavy black grid lines** (chart junk) fight with the data.
6. **Ugly numbers** like `1e6` on the axis instead of readable rupees.
7. **Not sorted**, so the ranking is hard to see.

</details>


```python
# ✅ The GOOD chart
revenue_lakh = (revenue / 100_000).sort_values()          # 1 lakh = 100,000 NPR

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(revenue_lakh.index, revenue_lakh.values, color="#457b9d")
for i, value in enumerate(revenue_lakh.values):
    ax.text(value + 0.5, i, f"{value:,.1f}", va="center")

ax.set_title("Buff momo earned the most revenue in 2025, Veg the least")
ax.set_xlabel("Revenue in 2025 (NPR lakh)")
ax.set_ylabel("Momo type")
ax.set_xlim(0, 90)                                         # starts at zero
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```


    
![png](07_matplotlib_files/07_matplotlib_38_0.png)
    


**Takeaway:** Buff momo brought in about NPR 80 lakh, roughly double Veg momo's NPR 38.5 lakh. Same data, but now the message is honest and instant.

## 9. Saving your chart

To put a chart in your APA report or a PowerPoint, save it as an image file.


```python
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(revenue_lakh.index, revenue_lakh.values, color="#457b9d")
ax.set_title("Revenue by momo type, 2025")
ax.set_xlabel("Revenue (NPR lakh)")
ax.set_ylabel("Momo type")

fig.savefig("momo_revenue.png", dpi=200, bbox_inches="tight")   # dpi = sharpness
plt.show()
print("Saved as momo_revenue.png")
```


    
![png](07_matplotlib_files/07_matplotlib_41_0.png)
    


    Saved as momo_revenue.png


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 savefig tips</p>

- Call `savefig` **before** `plt.show()`, otherwise you may save an empty canvas.
- `dpi=200` gives a sharp image for reports. `bbox_inches="tight"` trims extra white space.
- In Colab, the file appears in the **Files** panel on the left. Right-click → Download.

</div>

### ✍️ Your turn

Make a **professional** bar chart of the **average rating per room type** for the homestay. Requirements: a title that states the finding, axis labels, an x-axis starting at 0 (ratings run 1–5), the value on each bar, and no top/right box lines.


```python
# ✍️ Write your code below
# Hint: stays.groupby("room_type")["rating"].mean().sort_values()

```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
avg_rating = stays.groupby("room_type")["rating"].mean().sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(avg_rating.index, avg_rating.values, color="#2a9d8f")
for i, value in enumerate(avg_rating.values):
    ax.text(value + 0.05, i, f"{value:.2f}", va="center")
ax.set_title("All room types are rated about 4.2 out of 5")
ax.set_xlabel("Average guest rating (stars, out of 5)")
ax.set_ylabel("Room type")
ax.set_xlim(0, 5)
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```

</details>

## 🎲 Class activity: "Chart doctor"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. In pairs, find a chart in a Nepali newspaper, a bank's annual report, a Facebook post or a TV news screenshot.
2. Be the **chart doctor**: diagnose its problems using the makeover checklist (title, labels, units, zero baseline, colours, clutter, sorting).
3. Write a "prescription": which chart type should it be, and what would the better title say?
4. Bonus: redraw it in Matplotlib with made-up numbers. Share the before/after with the class.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **No title or units.** A chart without units ("Revenue" in what?) is a riddle, not a chart.
- **Bar charts not starting at zero.** Bar length must be honest. (Line charts may zoom in, but say so.)
- **Rainbow colours.** Use one colour, plus one highlight colour for the point you are making.
- **Pie charts with 8 slices.** Use a sorted bar chart instead.
- **Saving after `plt.show()`.** Call `fig.savefig(...)` first.
- **Overlapping panels in subplots.** Add `fig.tight_layout()`.

</div>

## ✅ Quick quiz

**1.** What is the difference between a Figure and an Axes?

<details markdown="1">
<summary>👀 Answer</summary>

The **Figure** is the whole canvas (the thangka scroll). An **Axes** is one chart drawn on it. One Figure can hold many Axes.

</details>

**2.** You want to show how NEA electricity bills changed month by month over two years. Which chart?

<details markdown="1">
<summary>👀 Answer</summary>

A **line chart** (trend over time).

</details>

**3.** You want to compare the number of eSewa, Khalti, bank and cash payments. Which chart?

<details markdown="1">
<summary>👀 Answer</summary>

A **sorted bar chart** (comparing categories).

</details>

**4.** Which line of code turns `12000` into `12,000` on the y-axis?

<details markdown="1">
<summary>👀 Answer</summary>

```py
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
```

</details>

**5.** Why is a bar chart with a y-axis starting at 3 million misleading?

<details markdown="1">
<summary>👀 Answer</summary>

Readers judge bars by their **length**. If the axis does not start at zero, small differences look huge (Veg momo looks close to zero even though it earned NPR 38 lakh).

</details>

## 📝 Assignment connection: Project Work, Data Visualization

Create **at least 4 Matplotlib charts** on your project dataset, covering **different perspectives**: trend, comparison, distribution and relationship. Submit a **notebook** plus a **1–2 page APA report**. Use this checklist, which follows the rubric:

- [ ] **Dataset:** a suitable dataset, loaded and briefly described. *(10%)*
- [ ] **Variety:** at least 4 charts of different types (e.g. line, bar, histogram, scatter). *(15%)*
- [ ] **Technical quality:** `fig, ax = plt.subplots()`, correct data, no errors, charts saved with `savefig`. *(15%)*
- [ ] **Design and clarity:** title that states the finding, labelled axes **with units**, readable numbers, zero baselines for bars, no chart junk, colour with purpose. *(15%)*
- [ ] **Takeaways:** a one-line caption under each chart. *(10%)*
- [ ] **Findings:** what the charts show together, in plain English. *(15%)*
- [ ] **Recommendations:** what the business should do. *(10%)*
- [ ] **Notebook quality, APA formatting and teamwork.** *(10%)*

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Tip for a high grade</p>

In your APA report, label each chart as "Figure 1", "Figure 2" and so on, with an italic title above it and a one-sentence note below. Then refer to it in the text: "As Figure 2 shows, Facebook brings more than one in three bookings."

</div>

## 📚 Go further

- Course Reader: **Module 04 – Matplotlib** (pp. 115–141).
- [Data visualization methods in Python (Machine Learning Mastery)](https://machinelearningmastery.com/data-visualization-methods-in-python/).
- [Matplotlib: Quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html) (official).
- [From Data to Viz: which chart should I use?](https://www.data-to-viz.com/) (a decision tree for chart types).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Matplotlib | Python's main library for drawing charts |
| Figure | The whole canvas that holds one or more charts |
| Axes | One single chart (with its own x-axis and y-axis) on the Figure |
| Resample | Re-group dates into bigger periods (days → months) |
| Annotation | An arrow and note pointing at an important spot on a chart |
| Chart junk | Decorations that do not help the message (heavy grids, 3D, rainbow colours) |
| Baseline | The starting value of an axis; bars should start at zero |
| Subplots | Several Axes arranged in a grid on one Figure |
| alpha | Transparency of marks (0 = invisible, 1 = solid) |
| dpi | Dots per inch: how sharp a saved image is |
