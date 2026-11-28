# Session 1.4 — CRISP-DM & Project Kickoff

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/04_crisp_dm_project.ipynb)

**Big idea:** Good analytics starts with a good question, not with code. CRISP-DM is a simple six-step map that keeps a data project focused on a real business problem from the first day to the last.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- **Frame a real-world analytics problem** using the CRISP-DM *Business Understanding* phase.
- **Define objectives, success criteria, data sources and stakeholders** for a project.
- **Produce a concept note and a team charter** for your team project.

</div>

🧭 **Where we are:** In the last three sessions you learned Python, Pandas and data cleaning. Today we step back and plan a whole project, and your team picks its problem. Next session is a hands-on lab where you clean and summarise an unseen dataset on your own.

## ▶️ Setup

Run the cell below first. Click it and press **Shift + Enter**. Today is mostly thinking and discussion, with a little code.


```python
# ▶️ SETUP — just run this cell (Shift + Enter). No need to understand it yet.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = "https://raw.githubusercontent.com/Aayush181509/MSAI-Tech510/main/data/"

def load_data(name):
    """Load a course dataset: local copy if present, otherwise from GitHub (Colab)."""
    local_path = os.path.join("..", "data", name)
    return pd.read_csv(local_path if os.path.exists(local_path) else DATA_URL + name)

print("Ready!")
```

    Ready!


## 1. Why do data projects fail?

Most failed data projects don't fail because of bad code. They fail because:

- nobody agreed on **what question** they were answering,
- the **data could not answer** that question,
- the results never reached **the people who make decisions**.

**CRISP-DM** (CRoss-Industry Standard Process for Data Mining) was created in 1999 by a group of companies to stop exactly these failures. It is still the most widely used process for data projects.

## 2. The 6 phases of CRISP-DM

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: opening a momo restaurant</p>

Imagine Dai wants to open a momo restaurant in Hetauda.

1. **Business Understanding:** *What exactly do I want?* "Earn NPR 50,000 profit a month by selling lunch momo to office workers." Who are the customers? What counts as success?
2. **Data Understanding:** *What do I know?* Visit the area, count people walking past at lunch, check competitors' prices, ask friends.
3. **Data Preparation:** *Get the ingredients ready.* Put the notes into one clean list, remove double-counted shops, fix the prices into the same unit.
4. **Modelling:** *Cook the recipe.* Calculate the expected customers, the best price, the break-even point.
5. **Evaluation:** *Taste before serving.* Does the plan really meet the NPR 50,000 goal? Did we miss something, like the rent increase?
6. **Deployment:** *Open the shop.* Put the plan into action, train staff, and keep watching the numbers.

And if the tasting fails, you go **back** to an earlier step. CRISP-DM is a **cycle**, not a straight line.

</div>


```python
# Drawing the CRISP-DM cycle
phases = ["1. Business\nUnderstanding", "2. Data\nUnderstanding", "3. Data\nPreparation",
          "4. Modelling", "5. Evaluation", "6. Deployment"]
angles = np.linspace(90, 90 - 360, len(phases), endpoint=False)   # clockwise from the top
x = np.cos(np.radians(angles))
y = np.sin(np.radians(angles))

fig, ax = plt.subplots(figsize=(7, 7))
for i in range(len(phases)):
    j = (i + 1) % len(phases)                                # the next phase
    ax.annotate("", xy=(x[j] * 0.8, y[j] * 0.8), xytext=(x[i] * 0.8, y[i] * 0.8),
                arrowprops=dict(arrowstyle="->", color="grey", lw=2,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(x[i], y[i], phases[i], ha="center", va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", fc="#ffe0b2" if i == 0 else "#e3f2fd", ec="grey"))
ax.text(0, 0, "DATA", ha="center", va="center", fontsize=18, fontweight="bold", color="#1565c0")
ax.set_xlim(-1.4, 1.4)
ax.set_ylim(-1.4, 1.4)
ax.axis("off")
ax.set_title("The CRISP-DM cycle (today's focus: phase 1)", fontsize=13)
plt.show()
```


    
![png](04_crisp_dm_project_files/04_crisp_dm_project_5_0.png)
    


| Phase | Key question | Typical output | In this course |
|---|---|---|---|
| 1. Business Understanding | What problem, for whom, and how will we know we succeeded? | Concept note, project charter | **Today** |
| 2. Data Understanding | What data exists? Is it good enough? | Data description, first look | Sessions 1.2, 1.5, Module 2 |
| 3. Data Preparation | How do we clean and shape it? | Clean dataset, cleaning log | Session 1.3 |
| 4. Modelling | What analysis or model answers the question? | Charts, statistics, ML models | Modules 2–3 |
| 5. Evaluation | Does it really answer the business question? | Findings checked against the goals | Every module |
| 6. Deployment | How do people use the results? | Report, dashboard, presentation | Final presentation |

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Think about it</p>

Which phase do you think takes the most time in a real project? (Most surveys say **Data Preparation**, often more than half the time. That's why Session 1.3 was so important.)

</div>

## 3. Phase 1 deep-dive: Business Understanding

Business Understanding answers six questions. Remember them as **"P-O-S-S-D-T"**:

| Item | Question | Tip |
|---|---|---|
| **P**roblem statement | What is wrong or unknown, for whom, and why does it matter? | One or two sentences, with numbers if possible |
| **O**bjectives | What exactly will we find out or build? | Make them **SMART** (see below) |
| **S**uccess metrics | How will we know the project worked? | Something you can measure |
| **S**takeholders | Who cares about the result? Who decides? | Name the roles |
| **D**ata sources | Where will the data come from? | Must be available *now*, with a link |
| **T**imeline & scope | What is in, what is out, and by when? | Saying "no" to extras keeps you on time |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 SMART objectives</p>

- **S**pecific: clear about what and who. *"Analyse weekday bookings"*, not *"Look at tourism"*.
- **M**easurable: has a number. *"Increase by 20%"*.
- **A**chievable: possible with your data, skills and time.
- **R**elevant: matters to the stakeholder.
- **T**ime-bound: has a deadline. *"By the end of Module 3"*.

</div>

## 4. Worked example: Chitlang homestay wants more weekday guests

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🏡 The story</p>

Aama runs a homestay in Chitlang. On Fridays and Saturdays it is full of guests from Kathmandu who come for strawberries, Kulekhani boating and the local wine. From Sunday to Thursday, she feels it is "almost empty". She asks your team: *"How can I get more weekday guests?"*

</div>

Here is how a team would fill in Business Understanding:

**Problem statement:**
*"The homestay believes weekday (Sunday–Thursday) occupancy is much lower than at weekends, so rooms and staff are idle for five days a week. We will use 2025 booking records to measure the weekday gap and identify which guest groups, channels and activities could fill weekday rooms."*

**SMART objectives:**

1. Measure the number of bookings and nights for each day of the week in 2025 (by week 6).
2. Compare weekday and weekend guests by origin, booking channel, room type and activity (by week 8).
3. Recommend at least **two** weekday offers, each supported by the data, for example a "Weekday Wine & Strawberry" package (by week 10).

**Success metrics:**

- The analysis clearly shows the size of the weekday gap (in bookings and nights).
- Each recommendation is linked to at least one chart or number.
- Business target for Aama: weekday bookings **+15%** over the next season (measured later, after deployment).

**Stakeholders:** Aama (owner and decision maker), homestay staff, the local homestay association, guests, and the team (analysts).

**Data sources:** `chitlang_homestay.csv` (700 bookings in 2025); optional: Nepal Tourism Board visitor statistics, public holiday calendar.

**Scope:**

| ✅ In scope | ❌ Out of scope |
|---|---|
| Bookings, nights, guests by weekday | Building a booking website |
| Guest origin, channel, activity | Price-setting for all Chitlang homestays |
| 2–3 recommendations | Measuring the actual result next season |

**Timeline:** Week 4 concept note → week 6 clean data and first summaries → week 8 charts and comparisons → week 10 recommendations → final presentation.

## 5. Data feasibility check: can our data answer the question?

Before promising anything, peek at the data. This is the bridge between Business Understanding and Data Understanding.


```python
homestay = load_data("chitlang_homestay.csv")
print("Shape:", homestay.shape)
homestay.head()
```

    Shape: (700, 11)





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
# Which columns do we have? Can they answer our objectives?
list(homestay.columns)
```




    ['booking_id',
     'check_in',
     'nights',
     'guests',
     'room_type',
     'guest_origin',
     'booking_channel',
     'price_per_night_npr',
     'activity',
     'rating',
     'total_bill_npr']




```python
# Objective 1 needs the day of the week: convert check_in to a real date first
homestay["check_in"] = pd.to_datetime(homestay["check_in"])
homestay["weekday"] = homestay["check_in"].dt.day_name()
homestay["weekday"].value_counts()
```




    weekday
    Sunday       110
    Thursday     106
    Saturday     102
    Wednesday     98
    Tuesday       96
    Friday        95
    Monday        93
    Name: count, dtype: int64



<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Surprise!</p>

Aama said weekdays were "almost empty". But **check-ins** are spread quite evenly over all seven days. What could explain the difference between her feeling and the data?

</div>


```python
# Weekend check-ins (Friday, Saturday) vs weekday check-ins: how long do guests stay?
homestay["is_weekend"] = homestay["weekday"].isin(["Friday", "Saturday"])
homestay.groupby("is_weekend")[["nights", "guests", "total_bill_npr"]].mean().round(1)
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
      <th>total_bill_npr</th>
    </tr>
    <tr>
      <th>is_weekend</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>2.2</td>
      <td>2.5</td>
      <td>8869.8</td>
    </tr>
    <tr>
      <th>True</th>
      <td>2.5</td>
      <td>2.6</td>
      <td>10321.8</td>
    </tr>
  </tbody>
</table>
</div>



Weekend guests stay a little longer and spend more, so weekends *feel* busier. This is exactly why we check the data **before** writing the final objectives. The data has changed the question: maybe the real issue is **weekday revenue per booking**, not the number of bookings.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Feasibility checklist</p>

- ✅ **We can answer:** bookings by weekday, nights, spending, origin, channel, activity.
- ⚠️ **Partly:** "occupancy" needs room capacity, which the data does not include. We would have to ask Aama how many rooms she has.
- ❌ **We cannot answer:** why people did *not* come (no data on people who never booked), or competitors' prices.

Writing these limits down early is a sign of a professional analyst, not a weak one.

</div>

### ✍️ Your turn

Check one more feasibility question: which **booking channel** brings the most weekday guests? Filter the weekday rows (`is_weekend == False`) and use `value_counts()` on `booking_channel`.


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
weekday_rows = homestay[homestay["is_weekend"] == False]
weekday_rows["booking_channel"].value_counts()
```

If Facebook brings the most weekday guests, one recommendation could be weekday offers advertised on Facebook.

</details>

## 6. Good vs bad problem statements

| ❌ Weak | Why it is weak | ✅ Better |
|---|---|---|
| "Analyse tourism in Nepal." | Too big, no stakeholder, no measure | "Which months and source countries drive foreign arrivals to Pokhara (2015–2024), to help hotels plan staff?" |
| "Use AI to predict the stock market." | Not achievable, no clear user | "Do NEPSE banking stock returns move with the NRB policy rate? A descriptive study for retail investors." |
| "Look at student data." | No question at all | "Do study hours and attendance explain SEE maths scores in Makwanpur schools, to guide extra classes?" |
| "Make a dashboard." | A dashboard is an output, not a problem | "Help a sahakari manager see late loan repayments by occupation each month, to target reminders." |

A good problem statement names **who**, **what**, **why it matters** and **what data** you will use.

## 7. Project idea seeds for Nepal 🌱

| # | Idea | Possible open data |
|---|---|---|
| 1 | Remittance inflows and their link to household spending | [NRB statistics](https://www.nrb.org.np/category/monthly-statistics/) |
| 2 | Tourist arrivals by country and month | [Nepal Tourism Board / MoCTCA statistics](https://www.tourism.gov.np/), Kaggle |
| 3 | Air quality in Kathmandu and the seasons | [OpenAQ](https://openaq.org/), Kaggle |
| 4 | Road accidents by province and vehicle type | [Open Data Nepal](https://opendatanepal.com/), Nepal Police reports |
| 5 | Food prices at Kalimati vegetable market | [Kalimati market daily prices](https://kalimatimarket.gov.np/), Kaggle |
| 6 | Earthquake 2015 damage and rebuilding | [Open Data Nepal](https://opendatanepal.com/), HDX |
| 7 | Literacy and school enrolment by district | [World Bank Open Data](https://data.worldbank.org/country/nepal), Census 2021 |
| 8 | Electricity access and use | [World Bank Open Data](https://data.worldbank.org/country/nepal), NEA annual reports |
| 9 | Digital payments growth (wallets, QR) | [NRB payment systems reports](https://www.nrb.org.np/) |
| 10 | Climate: rainfall and temperature trends | [World Bank Climate Portal](https://climateknowledgeportal.worldbank.org/country/nepal), Kaggle |

You can also use the course datasets (momo shop, cooperative loans, homestay) for practice, but your team project should use a **real, public** dataset.

## 8. How to find and judge a dataset

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

Choosing a dataset is like choosing a second-hand bike: check the **papers** (where it came from), **look underneath** (missing parts), and **take a test ride** (load it and try one question) before you buy.

</div>

- [ ] **Source:** Who made it? Is it an official or trustworthy source? Is there a link?
- [ ] **Licence:** Are you allowed to use it for study?
- [ ] **Size:** At least a few hundred rows and several useful columns.
- [ ] **Time:** Does it cover the years you care about? Is it recent enough?
- [ ] **Columns:** Do the columns match your objectives? (Do the feasibility check from section 5!)
- [ ] **Quality:** How many missing values? Odd codes? Documentation for the columns?
- [ ] **Format:** CSV or Excel is easiest. A PDF table means extra cleaning work.
- [ ] **Ethics:** Does it contain personal information? If yes, is it anonymised?

<div class="admonition danger" markdown="1">
<p class="admonition-title">🚨 Ethics reminder</p>

Never use data with names, phone numbers or citizenship numbers of real people unless it is officially anonymised and you have permission. "I found it online" is not permission.

</div>

## 9. Team charter: who does what?

Every team member does some of everything, but each person **leads** one area.

| Role | Leads on | Good fit if you... |
|---|---|---|
| **Project lead** | Timeline, meetings, submitting on time | like organising and reminding people |
| **Data wrangler** | Finding, loading and cleaning the data | enjoy puzzles and detail |
| **Visualiser** | Charts and dashboards | have an eye for design |
| **Storyteller / presenter** | Report writing, slides, final presentation | like explaining things to people |

```py
TEAM CHARTER
Team name: __________________        Members & roles:
  Project lead: __________  Data wrangler: __________
  Visualiser:   __________  Storyteller:   __________

How we communicate: (e.g. Viber/WhatsApp group, reply within 24 hours)
Meeting time:       (e.g. every Sunday 7 pm, 30 minutes online)
How we decide:      (e.g. discuss, then majority vote; lead breaks ties)
If someone misses a deadline: (e.g. message the group first, then inform the instructor)
Tools:              (Google Colab, shared Google Drive folder, ...)
Signed:             ______  ______  ______  ______
```

## 🎲 Class activity: "Problem pitch" speed round

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (20 minutes)</p>

1. In teams, pick one idea seed (or your own) and spend **5 minutes** preparing a pitch using **P-O-S-S-D-T**.
2. Each team gets **60 seconds** to pitch. A timer runs; when it rings, stop talking!
3. The other teams hold up cards: 🟢 clear and doable, 🟡 good idea but too big or vague, 🔴 no data or no clear question.
4. Each team gets one question from the class, such as *"Where exactly is your data?"* or *"Who will use your result?"*
5. Teams improve their problem statement for 3 minutes based on the feedback.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Choosing a dataset first and inventing a question later.** Start with the question, then check the data can answer it.
- **Problems that are too big** ("Nepal's economy"). Narrow by place, time and group.
- **No success metric.** If you can't say how to measure success, you can't evaluate the project.
- **Promising prediction or AI when the data is too small.** Descriptive analysis done well is valuable.
- **Data sources without links**, or data that "a friend will send later". Get the data **before** submitting.
- **One person doing everything.** Use the team charter and share the work.

</div>

## ✅ Quick quiz

**1.** List the 6 phases of CRISP-DM in order.

<details markdown="1">
<summary>👀 Answer</summary>

Business Understanding → Data Understanding → Data Preparation → Modelling → Evaluation → Deployment (and back again when needed).

</details>

**2.** Make this objective SMART: *"Look at momo sales."*

<details markdown="1">
<summary>👀 Answer</summary>

For example: *"By week 8, measure how daily momo plates sold change with temperature and festivals in 2025, and identify the two momo types with the biggest winter increase."*

</details>

**3.** In the homestay example, why did we check the data before finalising the objectives?

<details markdown="1">
<summary>👀 Answer</summary>

Because the data showed that check-ins were spread fairly evenly across the week, which challenged Aama's belief. The feasibility check also showed what the data **cannot** answer (occupancy needs room capacity). It is cheaper to change a question on day 1 than in week 10.

</details>

**4.** Name two stakeholders for a project on late sahakari loan repayments.

<details markdown="1">
<summary>👀 Answer</summary>

For example: the cooperative manager (decision maker), loan officers, the board, the members (borrowers), and the regulator (Department of Cooperatives).

</details>

## 📝 Assignment connection: Team Project Problem Selection #1 (10%)

Your team submits a **2–3 page concept note**. Use this checklist, which follows the rubric:

- [ ] **Problem statement:** who, what, why it matters, which data. *(20%)*
- [ ] **Objectives & success metrics:** 2–4 SMART objectives, each with a way to measure success. *(20%)*
- [ ] **Data sources:** name, **link**, size, columns, and your feasibility check (what it can and cannot answer). *(20%)*
- [ ] **Scope & timeline:** in-scope / out-of-scope table and a week-by-week plan. *(15%)*
- [ ] **Team charter:** roles, communication, meeting plan, decision rules. *(10%)*
- [ ] **Concept note quality:** clear headings, short paragraphs, correct references. *(10%)*
- [ ] **Accountability:** everyone contributes; note any AI tools used and how. *(5%)*

### Concept note template (copy and fill in)

```py
CONCEPT NOTE — [Project title]
Team: [name]     Members: [names and roles]     Date: [ ]

1. Background (3–5 sentences): Why does this topic matter in Nepal?
2. Problem statement (1–2 sentences): Who is affected, what is unknown or wrong, why it matters.
3. Objectives (SMART):
   O1: ...
   O2: ...
   O3: ...
4. Success metrics: How we will know each objective is met.
5. Stakeholders: Who will use the results, and how.
6. Data sources:
   - Name: ...   Link: https://...   Rows x columns: ...   Years: ...
   - Feasibility check: can answer ... / cannot answer ...
7. Scope: In scope: ...   Out of scope: ...
8. Timeline: Week 4: ... | Week 6: ... | Week 8: ... | Week 10: ... | Final: ...
9. Risks & ethics: (missing data, privacy, team availability)
10. Team charter: (paste the charter from section 9)
```

## 📚 Go further

- Course Reader: **Module 06 – CRISP-DM** (pp. 181–194).
- [CRISP-DM on Wikipedia](https://en.wikipedia.org/wiki/Cross-industry_standard_process_for_data_mining): a short, clear overview with the classic diagram.
- [World Bank Open Data: Nepal](https://data.worldbank.org/country/nepal) and [Open Data Nepal](https://opendatanepal.com/) to start your dataset hunt.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| CRISP-DM | A 6-phase cycle for running a data project |
| Business Understanding | Phase 1: agreeing on the problem and goals |
| Stakeholder | Anyone who cares about or is affected by the result |
| SMART | Specific, Measurable, Achievable, Relevant, Time-bound |
| Success metric | A measurable sign that the project worked |
| Scope | What the project will and will not do |
| Feasibility check | A quick test that the data can answer your question |
| Concept note | A short document proposing the project |
| Team charter | A team's agreement on roles and ways of working |
