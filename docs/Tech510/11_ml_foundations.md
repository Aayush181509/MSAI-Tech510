# Session 3.1 — Introduction to Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/11_ml_foundations.ipynb)

**Big idea:** Machine learning (ML) means letting the computer find the rules from past examples, instead of us writing every rule by hand. Give it enough examples with answers, and it learns to guess the answer for new cases.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- Explain the core ML words: **features**, **labels**, **training/test split**, **supervised** and **unsupervised** learning.
- Describe how **regression** answers "**how much?**" and **classification** answers "**will it happen?**".
- Relate ML to real uses: **prediction, forecasting, recommendation, classification** and **decision support**.

</div>

🧭 **Where we are:** In Module 2 you explored and visualised data to understand the *past*. Now, in Module 3, we use data to make careful guesses about the *future*. Next session (3.2) we build and evaluate several models ourselves.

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

import matplotlib.pyplot as plt
print("Ready! Pandas version:", pd.__version__)
```

    Ready! Pandas version: 3.1.1


## 1. What is machine learning?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the new chiya-shop helper</p>

A new helper, Bikash, starts work at a busy **chiya stall** near the bus park. Nobody gives him a rule book. He simply watches for a few weeks:

- The old man with the umbrella always orders **milk tea, less sugar**.
- The microbus drivers come at 7 am and want **black tea and two biscuits**.
- On cold, rainy days, almost everyone orders **ginger tea**.

After a month, Bikash starts making the order **before** the customer even speaks. Sometimes he is wrong, and then he adjusts.

That is machine learning. Bikash learned **patterns from experience** (past examples), not from rules someone typed in. A computer does the same thing, just with thousands of rows of data instead of a month of mornings.

</div>

Normal programming and machine learning work in opposite directions:

| | Normal programming | Machine learning |
|---|---|---|
| **We give the computer** | Rules + data | Data + the correct answers |
| **The computer gives back** | Answers | The **rules** (a "model") |
| **Example** | "If the bill is over NPR 5,000, add a discount" | "Here are 800 past loans and who paid late. You work out the warning signs." |

A **model** is simply the set of rules the computer has learned. Think of it as Bikash's experience, stored in a file.

## 2. Features and labels: clues and answers

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the detective's clues</p>

When a sahakari (cooperative) manager decides whether a member might repay a loan late, she looks at **clues**: income, loan size, how many times the member was late before. Then, months later, she learns the **answer**: did they pay late or not?

- **Features** = the clues (the columns we use to guess). Also called *inputs* or **X**.
- **Label** = the answer we want to predict. Also called the *target* or **y**.

</div>

Here is a tiny hand-made table of six cooperative members. Let us point at the features and the label.


```python
# A tiny made-up table: 6 members of a sahakari in Makwanpur
members = pd.DataFrame({
    "name":            ["Sita", "Ram", "Gita", "Hari", "Sunita", "Bishal"],
    "monthly_income":  [25000, 52000, 31000, 18000, 47000, 22000],
    "loan_amount":     [150000, 200000, 90000, 160000, 120000, 40000],
    "times_late_before": [3, 0, 1, 4, 0, 1],
    "repaid_late":     ["Yes", "No", "No", "Yes", "No", "No"],
})
members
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
      <th>monthly_income</th>
      <th>loan_amount</th>
      <th>times_late_before</th>
      <th>repaid_late</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Sita</td>
      <td>25000</td>
      <td>150000</td>
      <td>3</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ram</td>
      <td>52000</td>
      <td>200000</td>
      <td>0</td>
      <td>No</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Gita</td>
      <td>31000</td>
      <td>90000</td>
      <td>1</td>
      <td>No</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Hari</td>
      <td>18000</td>
      <td>160000</td>
      <td>4</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Sunita</td>
      <td>47000</td>
      <td>120000</td>
      <td>0</td>
      <td>No</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Bishal</td>
      <td>22000</td>
      <td>40000</td>
      <td>1</td>
      <td>No</td>
    </tr>
  </tbody>
</table>
</div>



- `monthly_income`, `loan_amount` and `times_late_before` are **features** (clues).
- `repaid_late` is the **label** (the answer).
- `name` is **neither**. A name is just an ID: it should never decide whether someone gets a loan.

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

A new member, **Kabita**, earns NPR 20,000 a month, wants a loan of NPR 170,000 and was late 3 times before. Looking only at the table above, would you guess **Yes** or **No** for late repayment? What "rule" did your brain use?

</div>

You probably noticed something like "*low income + big loan + many past late payments → late*". Congratulations: your brain just did machine learning on 6 rows! The computer does exactly this, but on hundreds or millions of rows.


```python
# In code, we split the table into X (features) and y (label)
X_small = members[["monthly_income", "loan_amount", "times_late_before"]]
y_small = members["repaid_late"]

print("Features (X):")
print(X_small)
print("\nLabel (y):", list(y_small))
```

    Features (X):
       monthly_income  loan_amount  times_late_before
    0           25000       150000                  3
    1           52000       200000                  0
    2           31000        90000                  1
    3           18000       160000                  4
    4           47000       120000                  0
    5           22000        40000                  1
    
    Label (y): ['Yes', 'No', 'No', 'Yes', 'No', 'No']


### ✍️ Your turn

A **momo shop** wants to predict *how many plates it will sell tomorrow*. Which of these are features and which one is the label? `temperature`, `is_festival`, `plates_sold`, `day_of_week`, `shop_owner_name`.


```python
# ✍️ Write your answer as comments below
# Features:
# Label:
```

<details markdown="1">
<summary>👀 Show answer</summary>

- **Features:** `temperature`, `is_festival`, `day_of_week` (clues we know before the day starts).
- **Label:** `plates_sold` (the answer we want to predict).
- `shop_owner_name` is not useful: it is the same every day, so it gives no clue.

</details>

## 3. Two big families: supervised and unsupervised

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: answer key vs mixed bag</p>

**Supervised learning = studying with an answer key.** Your SEE practice book has questions **and** the answers at the back. You practise, check, and correct yourself. The computer gets features **and** labels.

**Unsupervised learning = sorting a mixed bag with no labels.** After **Dashain shopping**, your mother empties one giant bag on the floor: clothes, sweets, tika items, kites, utensils. Nobody tells you the categories. You still naturally make piles of things that "go together". The computer gets features **only**, and finds groups by itself.

</div>

| | Supervised | Unsupervised |
|---|---|---|
| **Has labels (answers)?** | ✅ Yes | ❌ No |
| **Goal** | Predict the answer for new cases | Discover hidden groups or patterns |
| **Nepali example** | Will this sahakari member repay late? | Which kinds of shoppers visit our supermarket? |
| **Common methods** | Decision tree, KNN, linear regression | K-Means clustering |

### Supervised learning has two flavours

| Question type | Name | Answer looks like | Example |
|---|---|---|---|
| "**How much?** / How many?" | **Regression** | A number | How many plates of jhol momo will we sell tomorrow? How many units will NEA need next month? |
| "**Will it happen?** / Which one?" | **Classification** | A category (Yes/No, A/B/C) | Will this member repay late? Is this leaf healthy or diseased? |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Quick trick</p>

Look at the **label column**. If it holds **numbers you could average** (rupees, plates, kWh), it is **regression**. If it holds **categories** (Yes/No, Healthy/Sick, Gold/Silver), it is **classification**. If there is **no label at all**, it is **unsupervised**.

</div>

### ✍️ Your turn

For each problem, write **regression**, **classification** or **unsupervised**:

1. Predict next month's NEA electricity bill in rupees for a house.
2. Decide whether an eSewa transaction is fraud or genuine.
3. Group Chitlang homestay guests into types, with no labels given.
4. Predict a student's SEE GPA.
5. Predict whether a microbus will arrive late.


```python
# ✍️ Write your answers as comments
# 1.
# 2.
# 3.
# 4.
# 5.
```

<details markdown="1">
<summary>👀 Show answer</summary>

1. Regression (a number in rupees). 2. Classification (fraud / genuine). 3. Unsupervised (no labels, we look for groups). 4. Regression (a number). 5. Classification (late / on time).

</details>

## 4. Training and testing: practice papers vs the real exam

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: SEE practice papers</p>

Before the SEE, students practise with **past question papers**. That is **training**.

Then they sit the **real exam** with questions they have **never seen**. That is **testing**.

Now imagine a student who somehow gets the real exam paper a week early and memorises the answers. They score 100%, but did they actually learn maths? No! The score tells us nothing about their real skill.

So in ML we **hide** part of the data (usually 20%) as the "real exam". The model **never sees** it while learning. Only at the end do we test on it, to get an honest score. **No peeking!**

</div>

Let us load a real-looking dataset: **800 members of a sahakari (cooperative)** with their loans, and whether they **repaid late** (`1`) or **on time** (`0`). The data is synthetic practice data.


```python
loans = load_data("cooperative_loans.csv")
loans.head()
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
      <th>member_id</th>
      <th>age</th>
      <th>occupation</th>
      <th>district</th>
      <th>monthly_income_npr</th>
      <th>loan_amount_npr</th>
      <th>loan_term_months</th>
      <th>previous_late_payments</th>
      <th>repaid_late</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>M-3000</td>
      <td>30</td>
      <td>Shop Owner</td>
      <td>Lalitpur</td>
      <td>51800.0</td>
      <td>274000.0</td>
      <td>12</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>M-3001</td>
      <td>29</td>
      <td>Teacher</td>
      <td>Makwanpur</td>
      <td>49300.0</td>
      <td>366000.0</td>
      <td>36</td>
      <td>2</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>M-3002</td>
      <td>57</td>
      <td>Remittance Family</td>
      <td>Chitwan</td>
      <td>51000.0</td>
      <td>594000.0</td>
      <td>12</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>M-3003</td>
      <td>37</td>
      <td>Driver</td>
      <td>Lalitpur</td>
      <td>27200.0</td>
      <td>320000.0</td>
      <td>24</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>M-3004</td>
      <td>50</td>
      <td>Driver</td>
      <td>Chitwan</td>
      <td>25300.0</td>
      <td>272000.0</td>
      <td>24</td>
      <td>1</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# How many members paid late (1) vs on time (0)?
print(loans["repaid_late"].value_counts())
print("Share late:", round(loans["repaid_late"].mean() * 100, 1), "%")
```

    repaid_late
    0    485
    1    315
    Name: count, dtype: int64
    Share late: 39.4 %


### Step 1: separate the clues (X) from the answer (y)

For now we use only the **number** columns as clues. (Text columns like `occupation` need extra preparation, which we will see later.)


```python
feature_cols = ["age", "monthly_income_npr", "loan_amount_npr",
                "loan_term_months", "previous_late_payments"]

X = loans[feature_cols]      # the clues
y = loans["repaid_late"]     # the answer: 1 = late, 0 = on time

print("X shape:", X.shape, "| y shape:", y.shape)
```

    X shape: (800, 5) | y shape: (800,)


### Step 2: split into a practice set and an exam set


```python
from sklearn.model_selection import train_test_split

# 80% for practice (training), 20% hidden for the exam (testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training rows:", len(X_train))
print("Test rows    :", len(X_test))
```

    Training rows: 640
    Test rows    : 160


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 What do those settings mean?</p>

- `test_size=0.2` → keep 20% aside as the exam.
- `random_state=42` → shuffle the same way every time, so everyone in class gets the same result. (42 is just a habit; any number works.)
- `stratify=y` → keep the same share of late payers (about 39%) in both sets, like making sure both practice and exam papers cover every chapter.

</div>

## 5. Training our first model: a decision tree

A **decision tree** is a model that learns a list of **yes/no questions**, like a game of "20 questions". It is perfect for beginners because we can **see** the rules it learned.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the experienced loan officer</p>

An experienced sahakari loan officer has questions in her head: *"Is the loan short-term? Is the loan large compared to income? Has this person been late before?"* A decision tree learns similar questions automatically from the past data.

</div>


```python
from sklearn.tree import DecisionTreeClassifier

# max_depth=3 → the tree may ask at most 3 questions in a row (keeps it simple)
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)      # .fit() = "learn from the practice set"
print("Training finished! 🎉")
```

    Training finished! 🎉


That one line `tree.fit(...)` is where the learning happens. Now let us **look inside** the model.


```python
from sklearn.tree import plot_tree

plt.figure(figsize=(18, 8))
plot_tree(tree, feature_names=feature_cols, class_names=["On time", "Late"],
          filled=True, rounded=True, fontsize=9, impurity=False)
plt.title("The rules our decision tree learned from 640 past loans")
plt.show()
```


    
![png](11_ml_foundations_files/11_ml_foundations_25_0.png)
    


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 How to read the tree</p>

- Start at the **top box** and answer its question. If the answer is **True**, go **left**; if **False**, go **right**.
- `samples` = how many training members reached that box.
- `value` = how many were [on time, late] in that box.
- `class` = the tree's guess for members who end up there. **Orange** boxes lean "On time" and **blue** boxes lean "Late"; darker means more confident.

Notice the questions make business sense: **short loan terms** (bigger monthly instalments), **big loans compared to income**, and **many previous late payments** push towards "Late".

</div>

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

About 39% of members pay late. If a lazy model **always** guessed "On time", what accuracy would it get? Do you think our tree will beat that?

</div>

### Step 3: sit the exam (test the model)


```python
from sklearn.metrics import accuracy_score

predictions = tree.predict(X_test)      # the model answers the hidden exam
accuracy = accuracy_score(y_test, predictions)
print("Test accuracy:", round(accuracy * 100, 1), "%")
```

    Test accuracy: 66.2 %



```python
# Compare with the lazy "always guess On time" student
lazy_accuracy = (y_test == 0).mean()
print("Lazy guess accuracy:", round(lazy_accuracy * 100, 1), "%")
```

    Lazy guess accuracy: 60.6 %


**Accuracy** = the percentage of test members the model guessed correctly. Our tree beats the lazy guess, but it is far from perfect. That is normal and honest: people's lives are messy, and five columns cannot capture everything.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Always compare with a simple baseline</p>

"75% accuracy" sounds great until you learn that always saying "No" would give 80%. A **baseline** is the score of the laziest possible guess. A useful model must beat it.

</div>

### Step 4: predict for a new member


```python
# A new member walks into the sahakari office
new_member = pd.DataFrame({
    "age": [34],
    "monthly_income_npr": [22000],
    "loan_amount_npr": [250000],
    "loan_term_months": [12],
    "previous_late_payments": [2],
})
guess = tree.predict(new_member)[0]
chance = tree.predict_proba(new_member)[0][1]
print("Prediction:", "Late" if guess == 1 else "On time")
print("Estimated chance of late repayment:", round(chance * 100), "%")
```

    Prediction: Late
    Estimated chance of late repayment: 58 %


### ✍️ Your turn

Change the new member to a **civil servant earning NPR 60,000**, borrowing **NPR 200,000** for **36 months**, with **0** previous late payments. What does the tree predict? Follow the path in the tree picture to check.


```python
# ✍️ Write your code below
# Hint: copy the cell above and change the numbers


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
new_member = pd.DataFrame({"age": [45], "monthly_income_npr": [60000],
                           "loan_amount_npr": [200000], "loan_term_months": [36],
                           "previous_late_payments": [0]})
print(tree.predict(new_member)[0], tree.predict_proba(new_member)[0][1])
```

The term is more than 18 months and there were no previous late payments, so the tree follows the right-hand branch and predicts **On time** (0).

</details>

## 6. Overfitting: memorising the guide book

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the guide-book memoriser</p>

Two SEE students prepare for maths.

- **Anjali** understands *why* each method works.
- **Nabin** memorises every answer in the guide book word by word.

On the guide-book questions, Nabin scores 100%. On the real exam, the numbers are slightly different, and Nabin panics. Anjali does fine.

A model that memorises its training data instead of learning general patterns is **overfitting**. It looks brilliant in practice and fails in the real world.

</div>

Let us watch it happen. We let the tree ask more and more questions (a deeper tree) and compare its practice score and exam score.


```python
depths = [1, 2, 3, 5, 8, 12, 20]
train_scores, test_scores = [], []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, model.predict(X_train)) * 100)
    test_scores.append(accuracy_score(y_test, model.predict(X_test)) * 100)

pd.DataFrame({"max_depth": depths, "practice %": train_scores, "exam %": test_scores}).round(1)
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
      <th>max_depth</th>
      <th>practice %</th>
      <th>exam %</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>65.9</td>
      <td>65.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>68.9</td>
      <td>64.4</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>70.5</td>
      <td>66.2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>5</td>
      <td>75.5</td>
      <td>60.6</td>
    </tr>
    <tr>
      <th>4</th>
      <td>8</td>
      <td>86.4</td>
      <td>63.1</td>
    </tr>
    <tr>
      <th>5</th>
      <td>12</td>
      <td>99.2</td>
      <td>60.6</td>
    </tr>
    <tr>
      <th>6</th>
      <td>20</td>
      <td>100.0</td>
      <td>61.3</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(8, 4.5))
plt.plot(depths, train_scores, marker="o", label="Practice (training) accuracy")
plt.plot(depths, test_scores, marker="s", label="Exam (test) accuracy")
plt.title("Deeper trees memorise more, but do not do better on the exam")
plt.xlabel("Tree depth (how many questions in a row)")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```


    
![png](11_ml_foundations_files/11_ml_foundations_36_0.png)
    


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 What do you notice?</p>

The practice score climbs towards 100% as the tree gets deeper. The exam score does **not** follow; it actually drops. That gap is overfitting: the deep tree has memorised the 640 training members, including their random noise. This is exactly why we keep a hidden test set.

</div>

## 7. The ML workflow: a 6-step recipe

Every ML project, from a sahakari spreadsheet to Google's systems, follows roughly the same recipe. Think of it as cooking momo.

| Step | ML step | Momo kitchen | What we did today |
|---|---|---|---|
| 1 | **Ask a clear question** | Decide: buff or veg momo, for how many people? | "Will a member repay late?" |
| 2 | **Collect & clean the data** | Buy and wash the ingredients | Loaded `cooperative_loans.csv` |
| 3 | **Choose features (X) and label (y)** | Choose the filling and the wrapper | 5 number columns → `repaid_late` |
| 4 | **Split into train and test** | Keep one plate aside for the taste test | 80% / 20% with `train_test_split` |
| 5 | **Train the model** | Steam the momo | `tree.fit(X_train, y_train)` |
| 6 | **Evaluate, then use (carefully)** | Taste, adjust the spice, then serve | Accuracy vs baseline, then predict new members |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 The recipe loops</p>

Real projects go round this loop many times. A poor score at step 6 usually sends you back to step 2 or 3: better data or better clues help more than a fancier algorithm.

</div>

## 8. Where is ML used? A Nepal gallery

ML is used for five broad jobs: **prediction**, **forecasting** (prediction over time), **recommendation**, **classification** and **decision support** (helping a human decide, not replacing them).

| Use case | Type of task | Features (clues) | Label (answer) |
|---|---|---|---|
| ⚡ **NEA electricity demand** | Forecasting (regression) | Hour, temperature, festival days, past demand | Megawatts needed tomorrow evening |
| 🏦 **Bank / sahakari loan default** | Classification + decision support | Income, loan size, repayment history | Will default: Yes/No |
| 🛒 **Daraz product recommendations** | Recommendation | What you clicked, bought, searched | Products you are likely to buy |
| 🌾 **Crop disease from phone photos** | Classification | Pixels of a leaf photo | Healthy / blight / rust |
| ⛰️ **Landslide risk** | Classification / prediction | Rainfall, slope, soil, road cuts | High / low risk this monsoon |
| 🏥 **Hospital readmission** | Classification + decision support | Age, diagnosis, length of stay | Back within 30 days: Yes/No |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Decision support, not decision replacement</p>

In almost every row above, a **human** still makes the final call: the loan officer, the doctor, the district disaster office. The model gives a warning or a ranking, and the person adds context the data does not know (for example, "this farmer's crop insurance just paid out").

</div>

## 9. Ethics first: bias and fairness

<div class="admonition danger" markdown="1">
<p class="admonition-title">⚖️ When a model learns unfair habits</p>

A model learns from **past decisions**, and past decisions can be unfair.

Imagine a bank trained a model on old data in which farmers from a remote district were often given **short, expensive loans** because of an old policy. Those farmers paid late more often, **because of the loan terms**, not because they were less honest. A model trained on that data may learn "**district = remote → risky**" and keep rejecting good farmers. The unfairness becomes automatic and invisible.

Ask these questions about every model:

- **Who could be harmed** if the model is wrong? (A rejected loan can mean a missed planting season.)
- Does it treat groups (district, gender, caste, occupation) **differently for no good reason**?
- Are we using columns that **should not** decide, such as names, religion or ethnicity, or proxies for them?
- Is a **human** checking important decisions, and can a member **appeal**?

</div>

Let us at least *look* at how late repayment differs by district and occupation in our data.


```python
# Share of late repayments (%) by district and by occupation
print((loans.groupby("district")["repaid_late"].mean() * 100).round(1).sort_values())
print()
print((loans.groupby("occupation")["repaid_late"].mean() * 100).round(1).sort_values())
```

    district
    Kathmandu    34.7
    Chitwan      39.1
    Lalitpur     39.9
    Kaski        40.9
    Makwanpur    43.3
    Name: repaid_late, dtype: float64
    
    occupation
    Civil Servant        36.8
    Driver               36.8
    Remittance Family    37.6
    Shop Owner           38.0
    Teacher              41.2
    Farmer               43.6
    Name: repaid_late, dtype: float64


The differences are small here, but if we included `district` as a feature, the model might still lean on it. Checking results **group by group** is the first habit of responsible analysis. We go deeper in Session 3.2.

## 🎲 Class activity: "Be the algorithm"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

**Materials:** 20 paper cards prepared by the instructor. Each card describes one sahakari member: income, loan size, loan term and previous late payments. The **back** of the card says "Late" or "On time".

1. **Training (5 min):** In groups of four, take 14 cards and read **both sides**. Find **2–3 simple rules** that separate "Late" from "On time" (for example, "*if previous late ≥ 2 → Late*"). Write your rules on a sheet: this is your **model**.
2. **Testing (5 min):** The instructor reads out the 6 hidden cards (front side only). Each group uses **only its written rules** to guess. No changing rules now!
3. **Scoring (5 min):** Reveal the answers. Each group calculates its **accuracy** (correct ÷ 6).
4. **Discuss:** Which group had the most rules? Did more rules help, or did that group **overfit**? Did any rule feel **unfair** to someone?

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Testing on the training data** → a fake, too-high score. Always test on the hidden set.
- **Putting the label inside X** → the model "cheats" by reading the answer. Check that `y`'s column is not in `X`.
- **Using clues you won't have in time.** To predict tomorrow's momo sales, you cannot use tomorrow's revenue as a clue.
- **Forgetting the baseline.** Always compare with the lazy guess.
- **Trusting the model blindly.** A model is a helper with experience, not a judge.

</div>


```python
# A common error on purpose: asking the model about a column it never learned
try:
    tree.predict(pd.DataFrame({"age": [30], "monthly_income_npr": [40000]}))
except ValueError as error:
    print("ValueError:", str(error)[:120], "...")
    print("👉 Fix: give the model exactly the same feature columns it was trained on.")
```

    ValueError: The feature names should match those that were passed during fit.
    Feature names seen at fit time, yet now missing:
    - loa ...
    👉 Fix: give the model exactly the same feature columns it was trained on.


## ✅ Quick quiz

**1.** In the momo shop example, is `temperature` a feature or a label?

<details markdown="1">
<summary>👀 Answer</summary>

A **feature** (a clue). The label is what we want to predict, such as `plates_sold`.

</details>

**2.** What is the difference between supervised and unsupervised learning, in one sentence?

<details markdown="1">
<summary>👀 Answer</summary>

Supervised learning learns from examples **with** answers (labels) to predict answers; unsupervised learning has **no** answers and finds groups or patterns by itself.

</details>

**3.** "Predict how many tourists will stay in Chitlang next weekend." Regression or classification?

<details markdown="1">
<summary>👀 Answer</summary>

**Regression**: the answer is a number ("how many?").

</details>

**4.** Why do we keep a test set hidden from the model?

<details markdown="1">
<summary>👀 Answer</summary>

To get an **honest** score on data the model has never seen, like a real exam. Testing on practice data rewards memorising (overfitting).

</details>

**5.** A model gets 99% on training data and 60% on test data. What is happening?

<details markdown="1">
<summary>👀 Answer</summary>

**Overfitting**: it memorised the training data (the guide book) instead of learning general patterns. Try a simpler model (for example, a smaller `max_depth`) or get more data.

</details>

## 📝 Assignment connection: Discussion Questions "ML Foundation" (5%)

You will post answers in the class discussion and reply to classmates. The questions are:

1. Explain **supervised vs unsupervised** learning with **one example of each**.
2. Explain **features vs labels** with an example.
3. Describe a **classification** problem.
4. Describe a **regression** problem.
5. Why does **ML matter for decision-making**?

<div class="admonition tip" markdown="1">
<p class="admonition-title">🧩 Answer-planning template (fill in with your own ideas)</p>

For **each** question, plan four short parts:

| Part | What to write | Prompt to get you started |
|---|---|---|
| **Define** | One plain-English sentence | "In simple words, ___ means ___." |
| **Example** | A **Nepal-based** example of your own (not one from this notebook) | "For example, a ___ in ___ could use ___ to ___." |
| **Features / label** | Name the clues and the answer | "The clues would be ___, ___, ___ and the answer would be ___." |
| **Why it matters** | Who benefits, and one risk | "This helps ___ decide ___, but we must be careful about ___." |

For **question 5**, also mention **decision support** (a human stays in charge) and one **ethical** concern (bias, privacy or fairness).

</div>

**Checklist mapped to the rubric:**

- [ ] **Engagement (25%)**: answer all five questions, and post on time.
- [ ] **Quality (25%)**: correct definitions, **your own** Nepali examples, features and labels named clearly.
- [ ] **Peer interaction (25%)**: reply to at least two classmates with something useful: add an example, ask a question, or politely suggest a correction.
- [ ] **Professionalism (25%)**: clear writing, respectful tone, cite the readings where you use them.

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Integrity</p>

Do not copy the examples from this notebook or from an AI chatbot word for word. Graders reward **your own** thinking and local examples, such as your family's shop, your village's cooperative, or your workplace.

</div>

## 📚 Go further

- **Machine Learning Mastery with Python**, pp. 26–82 (the ML workflow and first models in Python).
- Course Reader: **Module 09** (pp. 296–312).
- [A visual introduction to machine learning (R2D3)](http://www.r2d3.us/visual-intro-to-machine-learning-part-1/): a beautiful scrolling story about decision trees.
- [Google: Introduction to Machine Learning](https://developers.google.com/machine-learning/intro-to-ml): short and free.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Machine learning (ML) | The computer learns rules from past examples |
| Model | The learned rules, stored and ready to make guesses |
| Feature (X) | A clue column used to make the guess |
| Label / target (y) | The answer column we want to predict |
| Supervised learning | Learning from examples that include the answers |
| Unsupervised learning | Finding groups or patterns with no answers given |
| Regression | Predicting a number ("how much?") |
| Classification | Predicting a category ("will it happen?", "which one?") |
| Training set | The practice data the model learns from |
| Test set | The hidden "real exam" data used for an honest score |
| Accuracy | Percentage of correct guesses on the test set |
| Baseline | The score of the laziest possible guess |
| Overfitting | Memorising the training data instead of learning general patterns |
| Bias (in ML) | When a model treats some groups unfairly, often copied from past data |
