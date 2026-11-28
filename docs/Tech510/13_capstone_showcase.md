# Session 3.3: Capstone Showcase & Final Report

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/13_capstone_showcase.ipynb)

A capstone is not a pile of charts. It's a story backed by evidence: a clear question, honest data work, a few strong visuals, a simple model, and recommendations someone can act on tomorrow.

<div class="admonition note" markdown="1">
<p class="admonition-title">Learning goals</p>

By the end of this session you can:

- Integrate data preparation, analysis, modelling and visualisation into one complete analytics story.
- Communicate evidence-based, responsible recommendations to stakeholders.
- Plan and deliver a professional final presentation and report.

</div>

Sessions 3.1 and 3.2 gave you the modelling tools. Today we put the whole course together, from loading a CSV in Module 1 to the models of Module 3. Next session (3.4) is for reflection, peer feedback and your portfolio.

<div class="admonition tip" markdown="1">
<p class="admonition-title">How to use this notebook</p>

Part 1 is a complete model mini-report on the Chitlang homestay data. Read it as an example of what a good report looks like, then borrow its structure for your own dataset. Part 2 has the guides: report structure, presentation plan, checklists and rubrics.

</div>

## Setup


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

import matplotlib.pyplot as plt
print("Ready. Pandas version:", pd.__version__)
```

    Ready. Pandas version: 3.1.1


## Part 1. Model mini-report: growing revenue at Chitlang homestays

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: a full dal bhat set</p>

One chart on its own is like being served only achar. A good capstone is the full thali: rice (a clear question), dal (clean data), tarkari (exploration), achar (one or two striking visuals), the meat or paneer (a model), and something sweet at the end (recommendations). Each part has its place.

</div>

### 1. The question (business understanding)

> **Client:** the Chitlang Homestay Association (a group of local homestay owners).
>
> **Problem:** owners want to earn more without simply raising prices for everyone.
>
> **Question:** *What drives the size of a guest's total bill, and what can owners do to increase revenue while keeping guests happy?*
>
> **Success looks like:** two or three practical actions supported by data, plus a simple tool to estimate a booking's bill.

<div class="admonition tip" markdown="1">
<p class="admonition-title">A good question is roughly SMART</p>

It's specific (homestays in Chitlang), measurable (the total bill in NPR) and actionable (owners can change room offers, stay length or prices), and there's a real person who will use the answer.

</div>

### 2. The data


```python
stays = load_data("chitlang_homestay.csv")
print("Rows, columns:", stays.shape)
stays.head()
```

    Rows, columns: (700, 11)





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




```python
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


**What this tells us:** 700 bookings from 2025 with 11 columns: dates, nights, guests, room type, guest origin, booking channel, price, activity, rating and the total bill. Two columns have missing values, `rating` and `activity`.

### 3. Cleaning (data preparation)


```python
# Check 1: duplicates
print("Duplicate bookings:", stays["booking_id"].duplicated().sum())

# Check 2: missing values
stays.isna().sum()[stays.isna().sum() > 0]
```

    Duplicate bookings: 0





    activity    144
    rating       20
    dtype: int64




```python
# Why is 'activity' missing? Look at the values that ARE there.
stays["activity"].value_counts(dropna=False)
```




    activity
    Hiking                157
    Strawberry Picking    148
    NaN                   144
    Kulekhani Boating     129
    Wine Tasting          122
    Name: count, dtype: int64



This one is easy to miss. The original file contains the word `"None"` for guests who did no activity, and Pandas reads the text "None" as a missing value. These aren't unknowns; they're real "no activity" answers, so we put the label back.


```python
stays["activity"] = stays["activity"].fillna("No activity")

# Ratings: 20 guests did not leave a rating. We keep the rows (the bill is still real)
# but remember that rating averages use only the 680 guests who rated.
stays["check_in"] = pd.to_datetime(stays["check_in"])
stays["month"] = stays["check_in"].dt.month
stays["is_peak"] = stays["month"].isin([10, 11, 12, 3, 4]).astype(int)   # Dashain/Tihar, winter, spring
print("Missing after cleaning:\n", stays.isna().sum()[stays.isna().sum() > 0])
```

    Missing after cleaning:
     rating    20
    dtype: int64


<div class="admonition tip" markdown="1">
<p class="admonition-title">Write down every cleaning decision</p>

In your report, list each decision and the reason for it: "*Filled 144 missing activities with 'No activity' because the blanks were real 'None' answers; kept 20 unrated stays because their bills are valid.*" Both graders and stakeholders want to see this.

</div>

### 4. Exploration (EDA)


```python
# Where does the money come from? Bookings and average bill per room type
by_room = stays.groupby("room_type").agg(
    bookings=("booking_id", "count"),
    avg_bill_npr=("total_bill_npr", "mean"),
    total_revenue_npr=("total_bill_npr", "sum")).round(0)
by_room["revenue_share_%"] = (by_room["total_revenue_npr"] / by_room["total_revenue_npr"].sum() * 100).round(1)
by_room.sort_values("avg_bill_npr")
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
      <th>bookings</th>
      <th>avg_bill_npr</th>
      <th>total_revenue_npr</th>
      <th>revenue_share_%</th>
    </tr>
    <tr>
      <th>room_type</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Standard</th>
      <td>360</td>
      <td>5946.0</td>
      <td>2140610.0</td>
      <td>33.0</td>
    </tr>
    <tr>
      <th>Deluxe</th>
      <td>188</td>
      <td>10650.0</td>
      <td>2002280.0</td>
      <td>30.8</td>
    </tr>
    <tr>
      <th>Family Cottage</th>
      <td>152</td>
      <td>15474.0</td>
      <td>2352030.0</td>
      <td>36.2</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Does price change in peak season?
stays.groupby("is_peak")["price_per_night_npr"].mean().round(0).rename({0: "Off-peak", 1: "Peak"})
```




    is_peak
    Off-peak    3643.0
    Peak        4625.0
    Name: price_per_night_npr, dtype: float64




```python
# How long do people stay?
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



**What this tells us:** Standard rooms are booked most, but Family Cottages bring in the biggest bills. Peak-season nights cost roughly 25% more. Most guests stay 1–3 nights and very few stay 5 or more.

### 5. Two key visuals


```python
# Visual 1: average bill by room type (horizontal bar, sorted, labelled)
avg_bill = stays.groupby("room_type")["total_bill_npr"].mean().sort_values()

plt.figure(figsize=(8, 4))
bars = plt.barh(avg_bill.index, avg_bill.values, color=["#9db4c0", "#5c6b73", "#e07a5f"])
plt.bar_label(bars, labels=[f"NPR {v:,.0f}" for v in avg_bill.values], padding=4)
plt.title("A Family Cottage booking earns about 2.6× a Standard room booking")
plt.xlabel("Average total bill per booking (NPR)")
plt.xlim(0, avg_bill.max() * 1.25)
plt.show()
```


    
![png](13_capstone_showcase_files/13_capstone_showcase_16_0.png)
    



```python
# Visual 2: average rating by length of stay
rating_by_nights = stays.groupby("nights")["rating"].mean()

plt.figure(figsize=(8, 4))
plt.plot(rating_by_nights.index, rating_by_nights.values, marker="o", color="#e07a5f")
plt.title("Guests who stay 4+ nights give slightly lower ratings")
plt.xlabel("Number of nights stayed")
plt.ylabel("Average rating (1–5 stars)")
plt.ylim(3.5, 4.5)
plt.grid(alpha=0.3)
plt.show()
```


    
![png](13_capstone_showcase_files/13_capstone_showcase_17_0.png)
    


Notice the chart titles. Each one states the finding ("A Family Cottage earns about 2.6×...") rather than just the topic ("Bill by room type"), so a busy owner gets the message from the title alone.

### 6. A simple model: estimating a booking's total bill

We use **linear regression** (from Session 3.2) to predict `total_bill_npr` from things the owner knows when the booking is made: nights, guests, room type and season.


```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Turn the text column room_type into 0/1 columns (Deluxe is the comparison room)
X = pd.get_dummies(stays[["nights", "guests", "room_type", "is_peak"]],
                   columns=["room_type"], drop_first=True, dtype=float)
y = stays["total_bill_npr"]
X.head(3)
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
      <th>is_peak</th>
      <th>room_type_Family Cottage</th>
      <th>room_type_Standard</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>5</td>
      <td>1</td>
      <td>0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>3</td>
      <td>2</td>
      <td>0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>2</td>
      <td>0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition note" markdown="1">
<p class="admonition-title">New term: dummy (one-hot) columns</p>

Models need numbers, not words. `get_dummies` turns `room_type` into yes/no columns such as `room_type_Standard` (1 if Standard, otherwise 0). The room type that's left out (Deluxe) becomes the comparison room.

</div>


```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)

pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, pred)), "NPR")
print("R² :", round(r2_score(y_test, pred), 2))
print("Average bill in the test set:", round(y_test.mean()), "NPR")
```

    MAE: 1503 NPR
    R² : 0.88
    Average bill in the test set: 9039 NPR



```python
pd.Series(model.coef_, index=X.columns).round(0)
```




    nights                      4297.0
    guests                        87.0
    is_peak                     1873.0
    room_type_Family Cottage    4967.0
    room_type_Standard         -3593.0
    dtype: float64



**What this tells us:** each extra night adds roughly NPR 4,300 to the bill, which makes stay length the biggest lever. A Family Cottage earns roughly NPR 5,000 more than a Deluxe room for the same nights, and a Standard room roughly NPR 3,600 less. A peak-season booking adds about NPR 1,900. The number of guests barely matters, because price is charged per room, not per person.

The model explains most of the variation (high R²) and is typically off by about NPR 1,500. That's good enough for planning, though not for exact invoices.

<div class="admonition warning" markdown="1">
<p class="admonition-title">Be honest about why the model looks so good</p>

The total bill is literally *nights × price per night*, so a high R² is expected. The model's real value is in explaining the levers (nights, room type, season) in rupees that owners understand. It hasn't discovered a hidden secret.

</div>

### 7. Recommendations (So what? → Now what?)

| Finding (What?) | So what? | Now what? (action) |
|---|---|---|
| Each extra night adds about NPR 4,300 | Longer stays are the biggest revenue lever | Offer a "Stay 3, pay for 2.5" package with strawberry picking or Kulekhani boating on day 3 |
| Family Cottages earn about 2.6× Standard rooms | Families and groups are high-value guests | Promote cottages for Dashain/Tihar family trips on Facebook (the largest channel) |
| Ratings dip for 4+ night stays | Long-stay guests may get bored or uncomfortable | Before pushing longer stays, add variety (a new activity, a menu change on day 4) and ask long-stay guests for feedback |

### 8. Limitations and responsible analysis

- **Synthetic data.** The patterns are realistic but made up; confirm them with real association records.
- **One year only.** We can't see long-term trends or the effect of events such as road closures.
- **Correlation, not causation.** Longer stays go with lower ratings, but we haven't shown why.
- **Missing ratings.** 20 guests didn't rate, and unhappy guests may be less likely to.
- **Privacy and fairness.** Guest data should be anonymised, and packages shouldn't quietly charge Indian or international guests more without a clear, published reason.

## Part 2. Guides for your own capstone

### The final report: structure mapped to the rubric

Aim for about 2,500–3,000 words plus visuals, using these headings in this order.

| # | Section | What to include | Rubric | Suggested words |
|---|---|---|---|---|
| 1 | **Problem statement** | The client, the question, why it matters, what success looks like | 10% | 250 |
| 2 | **Dataset** | Source, size, columns, time period, honest notes on quality | 10% | 250 |
| 3 | **Methodology** | The CRISP-DM steps you followed; every cleaning decision and why | 15% | 400 |
| 4 | **Analysis & visuals** | 3–5 clear charts, each with a finding title and a "What this tells us" line | 15% | 500 |
| 5 | **Model & results** | Model type and why, features/label, train/test, metric vs baseline; segmentation and k if used | 15% | 450 |
| 6 | **Findings** | 3–5 key findings in plain English, with numbers | 10% | 300 |
| 7 | **Recommendations** | Actions using the So what? → Now what? ladder, with who does what | 10% | 300 |
| 8 | **Limitations & responsible analysis** | Data limits, bias, privacy, fairness, a human in the loop | 10% | 250 |
| – | **Quality & integrity** | Clean notebook, references, AI-use statement, own work | 5% | – |

For the methodology section, remember that **CRISP-DM** (Course Reader Module 06) runs business understanding → data understanding → data preparation → modelling → evaluation → deployment. Like the trail from Kathmandu to Chitlang, you'll often double back a little, say from modelling to data preparation, before you reach the end. That's normal, and it's worth saying so in the report.

### The 12–15 minute presentation

| Time | Slide(s) | What to say | Presentation rubric |
|---|---|---|---|
| 0:00–1:30 | Title + hook | Who you are; one surprising number to grab attention | Context (15%) |
| 1:30–3:00 | The problem | The client and the question in one sentence | Context |
| 3:00–5:00 | Data & approach | Dataset in one slide; cleaning and method in one picture | Dataset & approach (15%) |
| 5:00–8:30 | Key findings | 2–3 visuals, one message per slide | Visuals & findings (20%) |
| 8:30–10:30 | Model results | What the model predicts, how good it is vs a baseline, what it means | Model results (15%) |
| 10:30–12:30 | Recommendations | 2–3 actions, who does them, expected benefit | Recommendations (15%) |
| 12:30–13:30 | Ethics & limits | Honest limits; privacy and fairness | Ethics (10%) |
| 13:30–15:00 | Close + Q&A | One-sentence takeaway, then questions | Delivery & teamwork (10%) |

<div class="admonition tip" markdown="1">
<p class="admonition-title">Delivery tips</p>

Every team member should speak, so plan the hand-overs ("Now Sita will show what the model found"). Keep to one idea per slide with big fonts, and leave code in the notebook rather than on slides. Rehearse twice with a timer; the findings section is where teams usually run over. And talk to the client, not to me: "Your homestay can..." works better than "Our R² is...".

</div>

### Turning numbers into recommendations: the ladder

Take every finding up all three steps.

1. **What?** The fact: "*Each extra night adds about NPR 4,300.*"
2. **So what?** Why it matters to the client: "*Longer stays are the biggest revenue lever.*"
3. **Now what?** A concrete action saying who, what and when: "*From next Dashain, owners offer a 3-night package with a free activity.*"

### Exercise

Take this finding up the ladder: "*Facebook brings the most bookings (255 of 700).*"


```python
# Write your ladder as comments
# What?
# So what?
# Now what?
```

<details markdown="1">
<summary>Show an example</summary>

- **What?** Facebook brings about 36% of all bookings.
- **So what?** It's the cheapest and most effective channel, so a weak Facebook page directly loses guests.
- **Now what?** The association runs a shared Facebook page with weekly photos and replies to messages within one hour, measured monthly.

</details>

### Responsible-analysis checklist

<div class="admonition danger" markdown="1">
<p class="admonition-title">Check before you submit</p>

- [ ] **Bias:** Could the data or model treat a group (district, gender, nationality, occupation) unfairly? Did you check results by group?
- [ ] **Privacy:** Are names, phone numbers and IDs removed or hidden? Would the people in your data be comfortable with how you used it?
- [ ] **Fairness:** Do your recommendations harm or exclude anyone? Is there a human who can override the model?
- [ ] **Data quality:** Did you report missing values, duplicates, outliers and how you handled them?
- [ ] **Honesty:** Did you mention correlation vs causation, small data and what your model cannot do?

</div>

### Preparing for Q&A

As a team, list about ten likely questions and practise your answers. The common ones are "*Why this model?*", "*How accurate is it compared with guessing?*", "*What would you do with more data?*" and "*Is this fair to ___?*".

A simple structure for answers is **PREP**: Point, Reason, Example, Point again. Keep each answer under 45 seconds. It's fine to say "We didn't test that, but here's how we would"; honesty scores better than bluffing. Keep a few backup slides (extra charts, the confusion matrix, the elbow plot) after your final slide.

### Common pitfalls

<div class="admonition warning" markdown="1">
<p class="admonition-title">Watch out for</p>

- No clear question: 20 charts with no story.
- Chart titles that only name the topic ("Sales by month") instead of the finding.
- Reporting accuracy without a baseline.
- Recommendations that don't come from your findings, or are too vague ("improve marketing").
- Hiding limitations. Every project has them, and showing them builds trust.
- A messy notebook: cells out of order, errors, no Markdown explanation.
- Reading slides word for word, or one person talking for 15 minutes.

</div>

## Class activity: Capstone gallery walk

<div class="admonition activity" markdown="1">
<p class="admonition-title">In class (40 minutes)</p>

1. **Set up (5 min).** Each team tapes three things to a wall "stall", like stalls at a Tihar mela: their question, their best chart and their top recommendation.
2. **Walk (20 min).** One team member stays at the stall to explain (2 minutes per visiting group). Everyone else visits at least four stalls.
3. **Sticky notes (during the walk).** At each stall you visit, leave one "Star" note (something strong) and one "Wish" note (something to improve).
4. **Vote (5 min).** Everyone gets three stickers, one each for Clearest story, Best visual and Most actionable recommendation. You can't vote for your own team.
5. **Debrief (10 min).** Winners share one tip. Teams read their wishes and choose two improvements for the final report.

</div>

## Check your understanding

**1.** Why is "Sales by month" a weaker chart title than "Sales double during Dashain"?

<details markdown="1">
<summary>Show answer</summary>

The second title tells the reader the finding. A busy stakeholder gets the message without studying the chart.

</details>

**2.** What are the three steps of the recommendation ladder?

<details markdown="1">
<summary>Show answer</summary>

What? (the fact) → So what? (why it matters to the client) → Now what? (a concrete action: who, what, when).

</details>

**3.** Your model has an R² of 0.95. Name one reason to be careful before celebrating.

<details markdown="1">
<summary>Show answer</summary>

The label may be almost a formula of the features (like *bill = nights × price*), or information from the future may have leaked into the features. Always ask why the score is so high.

</details>

**4.** Name four items on the responsible-analysis checklist.

<details markdown="1">
<summary>Show answer</summary>

Bias, privacy, fairness, data quality (and honesty about limitations).

</details>

## Linking to the assignment: Final Report & Presentation (20%)

**Final Report rubric checklist:**

- [ ] Problem statement *(10%)*
- [ ] Dataset description *(10%)*
- [ ] Methodology *(15%)*
- [ ] Analysis & visuals *(15%)*
- [ ] Model & results *(15%)*
- [ ] Findings *(10%)*
- [ ] Recommendations *(10%)*
- [ ] Limitations & responsible analysis *(10%)*
- [ ] Quality & integrity *(5%)*

**Presentation rubric checklist:**

- [ ] Context *(15%)*
- [ ] Dataset & approach *(15%)*
- [ ] Visuals & findings *(20%)*
- [ ] Model results *(15%)*
- [ ] Recommendations *(15%)*
- [ ] Ethics *(10%)*
- [ ] Delivery & teamwork *(10%)*

<div class="admonition fix" markdown="1">
<p class="admonition-title">Correction to the syllabus</p>

As in Session 3.2: if your capstone includes customer segmentation, use **K-Means** (unsupervised) and justify k with the elbow method and silhouette score. KNN is a classifier, not a segmentation method.

</div>

<div class="admonition tip" markdown="1">
<p class="admonition-title">Tip</p>

Submit a clean notebook that runs top to bottom (Runtime → Restart and run all in Colab), a report that uses the headings above, and slides that tell the same story. Add a short AI-use statement saying how you used tools such as ChatGPT or Claude, if at all.

</div>

## Further reading

- *Machine Learning Mastery with Python*, pp. 105–164 (evaluating and improving models end to end).
- Course Reader: Module 06, CRISP-DM (pp. 181–349).
- [Storytelling with Data blog](https://www.storytellingwithdata.com/blog): practical tips for clear charts and narratives.
- [Data Science Project Checklist (CRISP-DM overview, IBM)](https://www.ibm.com/docs/en/spss-modeler/saas?topic=dm-crisp-help-overview).

## Vocabulary

| Word | Plain meaning |
|---|---|
| Capstone | The final project that combines everything you learned |
| Stakeholder | A person who cares about, or acts on, your results |
| CRISP-DM | A standard 6-step method for data projects |
| Dummy (one-hot) columns | 0/1 columns that turn categories into numbers |
| Finding title | A chart title that states the main message |
| So what? → Now what? | The ladder from a fact to an action |
| Recommendation | A concrete action: who should do what, and when |
| Gallery walk | Teams display work on walls and visitors move around giving feedback |
| PREP | Point, Reason, Example, Point: a structure for answering questions |
