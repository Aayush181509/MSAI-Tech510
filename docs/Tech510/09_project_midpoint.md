# Session 2.4 — Mid-Project Review & Presentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/09_project_midpoint.ipynb)

**Big idea:** Halfway through a project, you stop, put all the pieces together (clean data, EDA, features, charts) and tell a clear story to an audience. Then you listen to feedback and improve your plan before building a model.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- **Integrate** cleaning, EDA, feature engineering and visualisation into one coherent mid-project deliverable.
- **Tell a data story** with "Context → Insight → Action" and slide titles that state the finding.
- **Propose a modelling approach** (regression, classification or clustering) that fits your business question.
- **Present** your progress in 8–10 minutes and **respond to feedback** with a revised plan.

</div>

🧭 **Where we are:** Sessions 2.1–2.3 taught EDA, Matplotlib and Seaborn. Today you combine them and present. Next session (2.5) is a lab where you choose and justify charts on an unseen dataset, and Module 3 then teaches the machine-learning models you propose today.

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
sns.set_theme(style="whitegrid", palette="colorblind")
print("Ready!")
```

    Ready!


## 1. Where is your project in CRISP-DM?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: building a house in Chitlang</p>

Building a data project is like building a house:

- **Business understanding** = deciding what kind of house the family needs.
- **Data understanding** (EDA) = testing the soil and checking the land.
- **Data preparation** (cleaning, features) = laying the foundation and pillars.
- **Modelling** = building the walls and roof.

Today is the **"pillars are up" inspection**. The engineer (your instructor) and the neighbours (your classmates) check the foundation **before** the roof goes on, because fixing a crooked pillar later is very expensive.

</div>

By today your team should have finished phases 1–3 and have a **plan** for phase 4, Modelling. The hand-off from Data Preparation to Modelling is the key moment: you need a clean table, a clear **target** (the thing you want to predict or group) and a set of useful **features**.

## 2. The whole pipeline in a few cells

Here is a complete mini-project on `chitlang_homestay.csv`, compressed into five steps. Your project notebook should follow the same order, with more detail in each step.

**Business question:** *"What drives a booking's total bill, and can we predict it at the time of booking?"*


```python
# STEP 1 — LOAD
stays = load_data("chitlang_homestay.csv")
print("Loaded:", stays.shape)
```

    Loaded: (700, 11)



```python
# STEP 2 — CLEAN
stays["check_in"] = pd.to_datetime(stays["check_in"])              # text -> date
stays = stays.drop_duplicates()                                    # remove exact copies
stays["activity"] = stays["activity"].fillna("No activity")       # the word "None" was read as missing
stays["rating_missing"] = stays["rating"].isna()                   # remember who did not rate
stays["rating"] = stays["rating"].fillna(stays["rating"].median()) # fill gaps with the median
print("Missing values left:", stays.isna().sum().sum())
```

    Missing values left: 0



```python
# STEP 3 — FEATURES
season_map = {10: "Dashain-Tihar", 11: "Dashain-Tihar", 12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring", 4: "Spring", 5: "Spring"}                # other months -> Monsoon
stays["season"] = stays["check_in"].dt.month.map(season_map).fillna("Monsoon")
stays["is_weekend"] = stays["check_in"].dt.day_of_week.isin([4, 5])   # Friday, Saturday
stays["is_domestic"] = stays["guest_origin"].isin(["Kathmandu Valley", "Other Nepal"])
stays["price_per_guest_npr"] = (stays["price_per_night_npr"] / stays["guests"]).round(0)
stays[["check_in", "season", "is_weekend", "is_domestic", "price_per_guest_npr"]].head(3)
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
      <th>season</th>
      <th>is_weekend</th>
      <th>is_domestic</th>
      <th>price_per_guest_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-01-02</td>
      <td>Winter</td>
      <td>False</td>
      <td>False</td>
      <td>2610.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2025-01-03</td>
      <td>Winter</td>
      <td>True</td>
      <td>True</td>
      <td>1275.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2025-01-04</td>
      <td>Winter</td>
      <td>True</td>
      <td>True</td>
      <td>2025.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# STEP 4a — CHART 1: what drives the bill? (title states the finding)
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=stays, x="nights", y="total_bill_npr", hue="nights", legend=False, palette="crest", ax=ax)
ax.set_title("Each extra night adds thousands of rupees to the bill")
ax.set_xlabel("Nights stayed")
ax.set_ylabel("Total bill (NPR)")
plt.show()
```


    
![png](09_project_midpoint_files/09_project_midpoint_8_0.png)
    


**Takeaway:** the bill climbs steadily with every extra night, so `nights` will be a key feature in our model.


```python
# STEP 4b — CHART 2: season effect
season_order = ["Winter", "Spring", "Monsoon", "Dashain-Tihar"]
avg_price = stays.groupby("season")["price_per_night_npr"].mean().reindex(season_order)

fig, ax = plt.subplots(figsize=(9, 5))
colours = ["#de8f05" if s == "Monsoon" else "#bbbbbb" for s in season_order]
ax.bar(avg_price.index, avg_price.values, color=colours)
ax.set_title("Monsoon rooms earn about NPR 1,200 less per night than Dashain-Tihar")
ax.set_xlabel("Season")
ax.set_ylabel("Average price per night (NPR)")
plt.show()
```


    
![png](09_project_midpoint_files/09_project_midpoint_10_0.png)
    


**Takeaway:** the monsoon is the weak season for prices, which points to a clear business action: monsoon packages.


```python
# STEP 5 — PROPOSED MODEL: write down the plan, then sanity-check it with a simple "baseline"
target = "total_bill_npr"
features = ["nights", "guests", "room_type", "season", "is_weekend", "booking_channel"]
print("Problem type : REGRESSION (the target is a number in NPR)")
print("Target       :", target)
print("Features     :", features)

# A baseline is the simplest possible guess. Any real model must beat it.
baseline_guess = stays[target].median()
baseline_error = (stays[target] - baseline_guess).abs().mean()
print(f"Baseline: always guess NPR {baseline_guess:,.0f} -> average error NPR {baseline_error:,.0f}")
```

    Problem type : REGRESSION (the target is a number in NPR)
    Target       : total_bill_npr
    Features     : ['nights', 'guests', 'room_type', 'season', 'is_weekend', 'booking_channel']
    Baseline: always guess NPR 7,440 -> average error NPR 4,569


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Why a baseline?</p>

If you always guess the median bill (NPR 7,440), you are wrong by about NPR 4,600 on average. In Module 3 your regression model must do **much better** than that, otherwise it is no smarter than a guess. Mentioning a baseline in your presentation instantly makes you sound professional.

</div>

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ A trap: data leakage</p>

We did **not** put `price_per_night_npr` into the feature list together with `nights`, because `total_bill_npr` = nights × price. Using both would be like predicting an SEE result after seeing the mark sheet. This mistake is called **data leakage**: the model "cheats" using information it would not really have. Always ask: "Would I know this column **before** the answer is known?"

</div>

## 3. Proposing a modelling approach

Your question decides the model family. Ask: **"What does the answer look like?"**

| If the answer is... | Model family | Nepali example | Module 3 tools |
|---|---|---|---|
| A **number** | **Regression** | "How many plates of momo will we sell tomorrow?" / "What will this booking's bill be?" | Linear regression |
| A **category** (yes/no, A/B/C) | **Classification** | "Will this sahakari member repay the loan late?" / "Will this guest give a 5-star rating?" | KNN, logistic regression |
| **No answer column**, just "find groups" | **Clustering** | "What kinds of customers shop at our supermarket?" (bulk buyers, snackers, families) | K-Means |

### ✍️ Your turn: match the question to the model

For each question, decide: regression, classification or clustering? Write your answers below, then check.

1. How many units of kiwi wine will the Chitlang shop sell next Dashain?
2. Will a Khalti user's payment be late (yes/no)?
3. Group Chitlang homestay guests into types based on spend, nights and activities.
4. Will an SEE student pass or fail based on attendance and study hours?
5. What will a household's NEA bill be next month?


```python
# ✍️ Write your answers as comments, e.g.
# 1 -> ?

```

<details markdown="1">
<summary>👀 Show answer</summary>

1. **Regression** (a number of units).
2. **Classification** (late / not late).
3. **Clustering** (no answer column; we want to discover groups).
4. **Classification** (pass / fail).
5. **Regression** (a number in NPR).

</details>

## 4. Data storytelling: Context → Insight → Action

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the Hulaki (post office) letter</p>

Your grandfather in the village does not want a letter full of numbers. He wants: **what is happening** (context), **what you noticed** (insight) and **what you will do** (action). A good data presentation is the same letter, written for a busy manager.

</div>

| Part | Question it answers | Homestay example |
|---|---|---|
| **Context** | What is the situation? | "The homestay had 700 bookings in 2025; the owner wants more income." |
| **Insight** | What did the data show? | "Monsoon prices are about 25% lower than Dashain-Tihar prices, but bookings are not much lower." |
| **Action** | So what should we do? | "Create monsoon packages with Kulekhani boating to raise the price per stay." |

### Three rules for slides

1. **One message per slide.** If a slide has two messages, split it.
2. **Titles that state the finding**, not the topic.
    - ❌ "Booking channels"
    - ✅ "Facebook brings more than 1 in 3 bookings"
3. **The chart supports the title.** Highlight the bar or point you are talking about, and grey out the rest.

### ✍️ Your turn

Rewrite these topic titles as finding titles, using what you learned about the homestay data.

- "Room types"
- "Ratings"
- "Weekend vs weekday"

<details markdown="1">
<summary>👀 Show answer</summary>

- "Family Cottages cost twice as much per night but are the cheapest per guest"
- "Guests are happy everywhere: every room type averages about 4.2 stars"
- "Friday and Saturday arrivals stay about 0.3 nights longer"

</details>

## 5. Your 8–10 minute presentation, slide by slide

| # | Slide | Time | What to show |
|---|---|---|---|
| 1 | Title & team | 0:30 | Project name, team members, one-line business question |
| 2 | Context | 1:00 | Who cares about this problem and why (the business owner's pain) |
| 3 | The data | 1:00 | Source, rows × columns, time period, key columns |
| 4 | Cleaning | 1:00 | Before → after: missing values, duplicates, wrong types, what you decided and why |
| 5 | EDA insight 1 | 1:00 | One chart, one finding title |
| 6 | EDA insight 2 | 1:00 | One chart, one finding title |
| 7 | Engineered features | 1:00 | 3+ new features and why each helps |
| 8 | Proposed model | 1:30 | Problem type, target, features, baseline, how you will measure success |
| 9 | Risks & next steps | 0:30 | Leakage, small data, missing values; timeline to the final project |
| 10 | Ask for feedback | 0:30 | "Two questions we would love your help with..." |
| | **Total** | **9:00** | Leaves about 1 minute of buffer |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Presentation tips</p>

- **Rehearse with a timer**, at least twice. Most teams run over on the data slide.
- **Every team member speaks.** Decide who presents which slides.
- **Large fonts:** chart labels at least 14 pt so the back row can read them.
- **No code on slides.** Show results; keep the notebook ready in case someone asks.
- End with the **action**, not with "thank you, any questions?" alone.

</div>

## 6. Giving and receiving feedback

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: tasting the dal at a bhoj</p>

At a wedding bhoj, when the cooks ask the elders to taste the dal, a good elder does not just say "bad!". They say: "The flavour is good (I like), I wish it had a little more salt (I wish), what if you added some jimbu (what if)?" Kind, specific and useful.

</div>

| Prompt | Purpose | Example |
|---|---|---|
| **I like...** | Name a real strength | "I like that your chart titles state the finding." |
| **I wish...** | Name one gap, kindly | "I wish you had explained why you filled missing ratings with the median." |
| **What if...** | Suggest an idea | "What if you predicted 'will this guest rate 5 stars' as a classification problem?" |

**When you receive feedback:** listen without arguing, write it down, say "thank you", ask one clarifying question if needed, and decide later which points to act on.

### Revised plan template

After the session, fill this in with your team and submit it with your slides.

| Feedback received | Who said it | Accept / Partly / Reject | What we will change | By when |
|---|---|---|---|---|
| "Explain the median fill" | Instructor | Accept | Add a sentence and a before/after count to the cleaning slide | Week 7 |
| "Try classification for ratings" | Team 3 | Partly | Keep regression as the main model; test rating ≥ 4.5 as a bonus | Week 9 |
| "Use a pie chart for channels" | Team 5 | Reject | A sorted bar chart compares channels more clearly (Session 2.2) | — |

## 🎲 Class activity: "Dragon's Den" peer review

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (the whole session)</p>

Each team "pitches" its project to a panel of **investors (the Dragons)**: 3–4 classmates from other teams plus the instructor. Investors hold **imaginary NPR 10 lakh** each.

1. The team presents for 8–10 minutes.
2. The Dragons ask questions for 3 minutes, then fill in the **scoring card** below.
3. Each Dragon decides how much of their NPR 10 lakh to "invest" and gives one **I like / I wish / What if**.
4. At the end, the team with the most investment wins the **"Best Startup in Chitlang"** title (and the right to choose the next presentation slot).

**Scoring card (1 = weak, 5 = excellent):**

| Criterion | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| The business question is clear | | | | | |
| The data is clean and well explained | | | | | |
| EDA insights are interesting and supported by charts | | | | | |
| Features make sense for the question | | | | | |
| The proposed model fits the question | | | | | |
| Slides have one message each, with finding titles | | | | | |
| Delivery: clear, on time, whole team involved | | | | | |
| **My investment (NPR, out of 10 lakh):** | | | | | |

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Too many charts.** Show your 2–3 best, not all 15.
- **Topic titles** ("Histogram of price") instead of finding titles.
- **Reading the slides aloud.** The slide shows the evidence; you tell the story.
- **Choosing a model because it sounds cool.** The question decides the model.
- **Data leakage:** using a column that contains the answer (e.g. price × nights to predict the bill).
- **Getting defensive about feedback.** Write it down, say thank you, decide later.

</div>

## ✅ Quick quiz

**1.** What are the three parts of a data story?

<details markdown="1">
<summary>👀 Answer</summary>

**Context → Insight → Action.**

</details>

**2.** A cooperative wants to know which members will miss their next EMI. Regression, classification or clustering?

<details markdown="1">
<summary>👀 Answer</summary>

**Classification**, because the answer is a category (will miss / will not miss).

</details>

**3.** Why do we calculate a baseline before building a model?

<details markdown="1">
<summary>👀 Answer</summary>

It is the simplest possible guess (e.g. always predict the median). A real model is only useful if it clearly **beats** the baseline.

</details>

**4.** Rewrite this slide title as a finding: "Monthly sales".

<details markdown="1">
<summary>👀 Answer</summary>

For example: "Momo sales peak in November and are lowest in June." Any title that states what the chart shows is correct.

</details>

## 📝 Assignment connection: Project Deliverable #2, Presentation (10%)

Give an **8–10 minute presentation** covering the cleaned dataset, EDA insights, engineered features, draft visuals and the proposed model, then submit a **revised plan** reflecting the feedback. Use this checklist, which follows the rubric:

- [ ] **Cleaned dataset:** before/after numbers for missing values, duplicates and types, and why you chose each fix. *(15%)*
- [ ] **EDA findings:** 2–3 clear insights, each with supporting evidence. *(15%)*
- [ ] **Engineered features:** at least 3, each with its business reason. *(15%)*
- [ ] **Draft visuals:** well-formatted charts with finding titles, labelled axes and units. *(15%)*
- [ ] **Modelling approach:** problem type, target, features, a baseline, how success will be measured, and leakage checked. *(15%)*
- [ ] **Feedback integration:** the completed revised plan table. *(15%)*
- [ ] **Delivery:** on time, every member speaks, clear storytelling. *(10%)*

## 📚 Go further

- Course Reader: **Module 06 – CRISP-DM, from Data Preparation to the Modelling hand-off** (pp. 195–258).
- [Storytelling with Data: blog and examples](https://www.storytellingwithdata.com/blog) (Cole Nussbaumer Knaflic).
- [scikit-learn: Choosing the right estimator](https://scikit-learn.org/stable/machine_learning_map.html) (a map from question to model family).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Pipeline | The fixed sequence of steps: load → clean → features → charts → model |
| Target | The column you want to predict |
| Feature | A column used to help make the prediction |
| Regression | Predicting a number |
| Classification | Predicting a category (yes/no, A/B/C) |
| Clustering | Finding natural groups when there is no answer column |
| Baseline | The simplest possible guess; a real model must beat it |
| Data leakage | Accidentally giving the model the answer through a feature |
| Data storytelling | Presenting data as Context → Insight → Action |
| Finding title | A slide or chart title that states the conclusion |
