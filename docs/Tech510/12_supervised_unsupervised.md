# Session 3.2 — Supervised & Unsupervised Learning in Practice

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/12_supervised_unsupervised.ipynb)

**Big idea:** Today we build three real models: one that answers "**will this member pay late?**" (classification), one that answers "**how many plates will we sell?**" (regression), and one that finds **customer groups nobody labelled** (clustering). Then we ask the most important question of all: *should we trust it?*

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- Train and evaluate a simple **classification** model (late-payment prediction) and a **regression** model (momo sales).
- Apply **KNN** (K-Nearest Neighbours) to classify new observations.
- Apply **K-Means** to segment customers **without labels**.
- Interpret model output **responsibly**, noting limitations and ethics.

</div>

🧭 **Where we are:** In Session 3.1 you learned features, labels, train/test splits and trained your first decision tree. Today we practise the main model types. Next session (3.3) you bring everything together in your capstone project.

<div class="admonition fix" markdown="1">
<p class="admonition-title">🛠️ Correction to the printed syllabus</p>

The printed assignment and rubric say: *"perform a **K-Nearest Neighbors (KNN) segmentation** and justify your choice of k"*. That mixes up two different methods:

- **KNN** is a **supervised classifier**. It needs **labels** (answers) and predicts a label for a new case.
- **Segmentation** (grouping customers **without** labels) is done with **K-Means clustering**, which is **unsupervised**.

Both have a "k", but it means different things: in **KNN**, k = **how many neighbours vote**; in **K-Means**, k = **how many groups** to make.

**For the assignment:** do your segmentation with **K-Means**, and justify k with the **elbow method** and the **silhouette score**. If you also use KNN, use it **as a classifier** and justify its k with a **k-vs-accuracy plot**. Both are shown in this notebook.

</div>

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

import matplotlib.pyplot as plt
print("Ready! Pandas version:", pd.__version__)
```

    Ready! Pandas version: 3.1.1


## KNN vs K-Means at a glance

Keep this table nearby. Students mix these two up every year.

| | **KNN** (K-Nearest Neighbours) | **K-Means** clustering |
|---|---|---|
| **Family** | Supervised (needs labels) | Unsupervised (no labels) |
| **Job** | **Classify** a new case: "Late or on time?" | **Segment** data into groups: "What kinds of customers do we have?" |
| **What "k" means** | How many **neighbours vote** | How many **groups** to make |
| **How to choose k** | Accuracy-vs-k plot (or cross-validation) | Elbow plot + silhouette score + business sense |
| **Output** | A label for each new case | A group number for every row |
| **Nepali picture** | "Ask your 5 nearest neighbours in the tole" | "Sort the Dashain shopping bag into piles" |

## Part A — Classification with KNN: "Will this member repay late?"

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: you are the average of your 5 nearest neighbours</p>

A new family moves into your **tole** (neighbourhood). Will they join the Tihar deusi-bhailo? You don't know them yet, so you look at the **5 houses closest to them**. If 4 of those 5 houses join every year, you guess: "Yes, probably!"

That is **K-Nearest Neighbours (KNN)** with k = 5. To classify a new sahakari member, KNN finds the **k past members most similar** to them (similar income, loan size, age...) and lets them **vote**. The majority wins.

</div>


```python
loans = load_data("cooperative_loans.csv")
feature_cols = ["age", "monthly_income_npr", "loan_amount_npr",
                "loan_term_months", "previous_late_payments"]
X = loans[feature_cols]
y = loans["repaid_late"]       # 1 = paid late, 0 = on time
loans.head(3)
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
  </tbody>
</table>
</div>




```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Training:", X_train.shape, "| Test:", X_test.shape)
```

    Training: (640, 5) | Test: (160, 5)


### A1. Scaling: making the clues fair

KNN measures **distance**: how far apart two members are. But look at the numbers: income is in **tens of thousands** of rupees, while previous late payments are **0 to 5**.


```python
X_train.describe().loc[["min", "max", "mean"]].round(0)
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
      <th>age</th>
      <th>monthly_income_npr</th>
      <th>loan_amount_npr</th>
      <th>loan_term_months</th>
      <th>previous_late_payments</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>min</th>
      <td>21.0</td>
      <td>10000.0</td>
      <td>34000.0</td>
      <td>12.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>max</th>
      <td>64.0</td>
      <td>74600.0</td>
      <td>742000.0</td>
      <td>48.0</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>43.0</td>
      <td>41094.0</td>
      <td>280878.0</td>
      <td>30.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: marks out of 100 vs out of 25</p>

Sita scored **80 out of 100** in Maths and **20 out of 25** in Computer. Is she better at Maths? No, both are 80%! You must put both on the **same scale** before comparing.

Without scaling, KNN thinks a difference of NPR 1,000 in income is **1,000 times** more important than one extra late payment. Income would "shout" and every other clue would "whisper".

**StandardScaler** converts every column to the same scale: "how many steps above or below average is this person?" After scaling, 0 means average, +1 means one step above average and −1 means one step below.

</div>


```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)                          # learn the average and spread from TRAINING data only
X_train_s = scaler.transform(X_train)        # scale the practice set
X_test_s = scaler.transform(X_test)          # scale the exam set the same way

pd.DataFrame(X_train_s, columns=feature_cols).describe().loc[["mean", "std"]].round(2)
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
      <th>age</th>
      <th>monthly_income_npr</th>
      <th>loan_amount_npr</th>
      <th>loan_term_months</th>
      <th>previous_late_payments</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>mean</th>
      <td>-0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>-0.0</td>
      <td>-0.0</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>



Now every column has an average of 0 and the same spread of 1. Fair comparison!

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Fit the scaler on training data only</p>

We `fit` the scaler on the **training** set, then apply it to the test set. If we fit it on all the data, a little information from the "exam" leaks into "practice". That is a small form of peeking.

</div>

### A2. Train and test a KNN classifier


```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

knn = KNeighborsClassifier(n_neighbors=5)   # k = 5 neighbours vote
knn.fit(X_train_s, y_train)

knn_pred = knn.predict(X_test_s)
print("KNN (k=5) test accuracy:", round(accuracy_score(y_test, knn_pred) * 100, 1), "%")
print("Lazy baseline (always 'on time'):", round((y_test == 0).mean() * 100, 1), "%")
```

    KNN (k=5) test accuracy: 66.9 %
    Lazy baseline (always 'on time'): 60.6 %


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

What will happen to accuracy if we **forget to scale** and train KNN on the raw rupee numbers?

</div>


```python
knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print("KNN WITHOUT scaling:", round(accuracy_score(y_test, knn_raw.predict(X_test)) * 100, 1), "%")
```

    KNN WITHOUT scaling: 47.5 %


Without scaling, KNN does worse than the lazy guess! Income and loan amount drowned out the other clues. **Always scale before KNN** (and before K-Means).

### A3. The confusion matrix: where exactly is the model wrong?

Accuracy is one number. But **which** mistakes does the model make? There are two kinds of wrong.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: airport security at Tribhuvan Airport</p>

The scanner beeps for some bags and not for others.

- ✅ **True positive:** beeps, and the bag really has a forbidden item.
- ✅ **True negative:** silent, and the bag is fine.
- ❌ **False positive (false alarm):** beeps, but it was only a steel tiffin box. Annoying, but safe.
- ❌ **False negative (missed):** silent, but there *was* a knife. Dangerous!

For our sahakari, "positive" = **predicted late**. A **false negative** means a risky member was approved with no extra support. A **false positive** means a reliable member got extra checks they did not need.

</div>


```python
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(
    y_test, knn_pred, display_labels=["On time", "Late"], cmap="Blues")
plt.title("KNN (k=5): what it predicted vs what really happened")
plt.xlabel("Model predicted")
plt.ylabel("What really happened")
plt.show()
```


    
![png](12_supervised_unsupervised_files/12_supervised_unsupervised_18_0.png)
    


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 How to read it</p>

- The **diagonal** (top-left and bottom-right) = correct guesses.
- **Top-right** = false alarms (said "Late", but they paid on time).
- **Bottom-left** = missed cases (said "On time", but they paid late).

Two more words, one line each:

- **Precision**: when the model says "Late", how often is it right? (Few false alarms = high precision.)
- **Recall**: of all members who really paid late, how many did the model catch? (Few misses = high recall.)

</div>


```python
from sklearn.metrics import precision_score, recall_score

print("Precision:", round(precision_score(y_test, knn_pred) * 100, 1), "%")
print("Recall   :", round(recall_score(y_test, knn_pred) * 100, 1), "%")
```

    Precision: 58.6 %
    Recall   : 54.0 %


For a sahakari, **recall** usually matters more: missing a risky loan costs the cooperative money, while a false alarm only means an extra friendly phone call.

### A4. Choosing k: how many neighbours should vote?

k = 1 means "copy your single nearest neighbour", which is very jumpy (think of overfitting). A huge k means "ask the whole village", which ignores local detail. We try many values and look.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: pre-board exams</p>

Schools hold **pre-board (send-up) exams** before the SEE, so the real exam stays untouched. We do the same: we test each k on **mock exams cut from the training data** (this is called **cross-validation**), and keep the real test set for the very end.

</div>


```python
from sklearn.model_selection import cross_val_score

k_values = list(range(1, 32, 2))     # odd numbers 1, 3, 5, ... 31 (odd avoids tied votes)
cv_scores = []
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(model, X_train_s, y_train, cv=5)   # 5 mock exams
    cv_scores.append(scores.mean() * 100)

best_k = k_values[int(np.argmax(cv_scores))]
print("Best k on the mock exams:", best_k)
```

    Best k on the mock exams: 15



```python
plt.figure(figsize=(8, 4.5))
plt.plot(k_values, cv_scores, marker="o")
plt.axvline(best_k, color="red", linestyle="--", label=f"Best k = {best_k}")
plt.title("KNN: choosing k (how many neighbours vote)")
plt.xlabel("k (number of neighbours)")
plt.ylabel("Mock-exam accuracy (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```


    
![png](12_supervised_unsupervised_files/12_supervised_unsupervised_24_0.png)
    


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 How to justify k in your report</p>

"We tried odd values of k from 1 to 31 using 5-fold cross-validation on the training data. Accuracy was low and unstable for very small k, rose and then levelled off. We chose k = ___ because it gave the highest average accuracy, and nearby values were similar, so the choice is stable."

</div>


```python
# Final honest score with the chosen k on the untouched test set
final_knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_s, y_train)
print(f"KNN (k={best_k}) test accuracy:",
      round(accuracy_score(y_test, final_knn.predict(X_test_s)) * 100, 1), "%")
```

    KNN (k=15) test accuracy: 69.4 %


### A5. Predict for a new member


```python
new_member = pd.DataFrame({
    "age": [29], "monthly_income_npr": [24000], "loan_amount_npr": [220000],
    "loan_term_months": [12], "previous_late_payments": [1]})

new_member_s = scaler.transform(new_member)          # same scaling as before!
chance_late = final_knn.predict_proba(new_member_s)[0][1]
print("Prediction:", "Late" if final_knn.predict(new_member_s)[0] == 1 else "On time")
print(f"{round(chance_late * best_k)} of the {best_k} nearest neighbours paid late")
```

    Prediction: Late
    10 of the 15 nearest neighbours paid late


### ✍️ Your turn

Try a member aged **50**, income **NPR 55,000**, loan **NPR 150,000**, term **48 months**, **0** previous late payments. Remember to **scale** first.


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
m = pd.DataFrame({"age": [50], "monthly_income_npr": [55000], "loan_amount_npr": [150000],
                  "loan_term_months": [48], "previous_late_payments": [0]})
print(final_knn.predict(scaler.transform(m)), final_knn.predict_proba(scaler.transform(m)))
```

A small loan, a long term and a clean history: the neighbours vote **On time**.

</details>

### A6. Bonus: compare with logistic regression

**Logistic regression** is another popular classifier. Instead of asking neighbours, it gives each clue a **weight** and adds them up into a probability, a bit like a scorecard a bank officer fills in.


```python
from sklearn.linear_model import LogisticRegression

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_s, y_train)
print("Logistic regression test accuracy:",
      round(accuracy_score(y_test, logreg.predict(X_test_s)) * 100, 1), "%")
```

    Logistic regression test accuracy: 72.5 %



```python
# Which clues push towards "late"? (positive = more risk, negative = less risk)
pd.Series(logreg.coef_[0], index=feature_cols).round(2).sort_values()
```




    loan_term_months         -0.52
    monthly_income_npr       -0.49
    age                      -0.15
    loan_amount_npr           0.56
    previous_late_payments    0.60
    dtype: float64



On this data, logistic regression does a little better than KNN, **and** it is easier to explain: more previous late payments and bigger loans push risk up, while longer terms (smaller monthly instalments) and higher income push it down. In real projects, **try more than one model** and pick the one that is accurate **and** explainable.

## Part B — Regression: "How many plates of jhol momo will we sell?"

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the momo dai's rule of thumb</p>

Every momo shop owner has a feeling like: *"When it is cold, people want hot jhol momo. On Saturdays it gets busy. During Dashain and Tihar, it is crazy."*

**Linear regression** turns that feeling into numbers: "start from a base number of plates, add **X plates** for every degree colder, **Y plates** on weekends and **Z plates** on festival days."

</div>


```python
momo = load_data("momo_shop_sales.csv")
jhol = momo[momo["momo_type"] == "Jhol"].copy()     # only jhol momo
jhol[["date", "plates_sold", "temperature_c", "is_weekend", "is_festival"]].head()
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
      <th>temperature_c</th>
      <th>is_weekend</th>
      <th>is_festival</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1095</th>
      <td>2025-01-01</td>
      <td>105</td>
      <td>4.8</td>
      <td>False</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1096</th>
      <td>2025-01-02</td>
      <td>109</td>
      <td>10.3</td>
      <td>False</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1097</th>
      <td>2025-01-03</td>
      <td>129</td>
      <td>6.0</td>
      <td>True</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1098</th>
      <td>2025-01-04</td>
      <td>134</td>
      <td>10.9</td>
      <td>True</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1099</th>
      <td>2025-01-05</td>
      <td>105</td>
      <td>8.0</td>
      <td>False</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(8, 4.5))
plt.scatter(jhol["temperature_c"], jhol["plates_sold"], alpha=0.5)
plt.title("Jhol momo: colder days sell more plates")
plt.xlabel("Temperature (°C)")
plt.ylabel("Plates sold per day")
plt.show()
```


    
![png](12_supervised_unsupervised_files/12_supervised_unsupervised_38_0.png)
    



```python
from sklearn.linear_model import LinearRegression

reg_features = ["temperature_c", "is_weekend", "is_festival"]
Xr = jhol[reg_features].astype(float)   # True/False → 1.0/0.0
yr = jhol["plates_sold"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=42)

reg = LinearRegression()
reg.fit(Xr_train, yr_train)
print("Trained on", len(Xr_train), "days; testing on", len(Xr_test), "days")
```

    Trained on 292 days; testing on 73 days


### B1. Reading the coefficients in plain words

Each **coefficient** says how much the prediction changes when that clue goes up by one (keeping the others the same).


```python
coef = pd.Series(reg.coef_, index=reg_features).round(1)
print(coef)
print("Starting point (intercept):", round(reg.intercept_, 1), "plates")
```

    temperature_c    -2.4
    is_weekend       26.9
    is_festival      43.8
    dtype: float64
    Starting point (intercept): 131.0 plates



```python
print(f"• Every 1°C COLDER → about {abs(coef['temperature_c'])} MORE plates of jhol momo.")
print(f"• A weekend day     → about {coef['is_weekend']} more plates.")
print(f"• A festival day    → about {coef['is_festival']} more plates.")
```

    • Every 1°C COLDER → about 2.4 MORE plates of jhol momo.
    • A weekend day     → about 26.9 more plates.
    • A festival day    → about 43.8 more plates.


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

Tomorrow is a **Saturday** (weekend), **not** a festival, and the forecast is **8°C**. Roughly how many plates should the shop prepare? Make a guess using the coefficients, then run the cell.

</div>


```python
tomorrow = pd.DataFrame({"temperature_c": [8.0], "is_weekend": [1.0], "is_festival": [0.0]})
print("Predicted plates:", round(reg.predict(tomorrow)[0]))
```

    Predicted plates: 138


### B2. How good is it? MAE and R² in plain words


```python
from sklearn.metrics import mean_absolute_error, r2_score

yr_pred = reg.predict(Xr_test)
mae = mean_absolute_error(yr_test, yr_pred)
r2 = r2_score(yr_test, yr_pred)
print("MAE:", round(mae, 1), "plates")
print("R² :", round(r2, 2))
```

    MAE: 10.8 plates
    R² : 0.7


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 What these numbers mean</p>

- **MAE (Mean Absolute Error)**: on an average day, the prediction is off by about this many plates. Lower is better. For the shop: "prepare the predicted number, plus a small buffer of about one MAE".
- **R² (R-squared)**: how much of the ups and downs in sales the model explains, from 0 (nothing) to 1 (everything). An R² of 0.7 means temperature, weekends and festivals explain about **70%** of the day-to-day changes. The rest is things we didn't measure: rain, a cricket match, a road blockade.

</div>


```python
plt.figure(figsize=(6, 6))
plt.scatter(yr_test, yr_pred, alpha=0.6)
low, high = yr_test.min(), yr_test.max()
plt.plot([low, high], [low, high], color="red", linestyle="--", label="Perfect prediction")
plt.title("Jhol momo: predicted vs actual plates (test days)")
plt.xlabel("Actual plates sold")
plt.ylabel("Predicted plates sold")
plt.legend()
plt.show()
```


    
![png](12_supervised_unsupervised_files/12_supervised_unsupervised_48_0.png)
    


Dots close to the red line are good predictions. Dots far away are days the model got wrong. Ask the shop owner what happened on those days!

### ✍️ Your turn

Repeat the regression for **Buff** momo. Is the temperature effect bigger or smaller than for jhol? Why might that be?


```python
# ✍️ Write your code below
# Hint: filter momo_type == "Buff", then copy the steps above


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
buff = momo[momo["momo_type"] == "Buff"]
Xb = buff[reg_features].astype(float)
reg_b = LinearRegression().fit(Xb, buff["plates_sold"])
print(pd.Series(reg_b.coef_, index=reg_features).round(1))
```

The temperature effect for buff is much **smaller** (about 1 plate per degree instead of about 2.5). Hot soup (jhol) is what people crave on cold days; steamed buff momo sells well all year.

</details>

## Part C — Unsupervised: K-Means customer segments

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: sorting the Dashain shopping bag</p>

A Bhatbhateni-style supermarket has 320 loyalty-card customers. Nobody has labelled them as "families" or "students". **K-Means** looks at how much each customer spends, how often they come and how old they are, and sorts them into **k piles** of similar people. Then **we** look at each pile and give it a name.

How it works, in three steps:

1. Drop **k** flags at random spots (the group centres).
2. Every customer walks to their **nearest flag**.
3. Move each flag to the **middle** of its group. Repeat steps 2–3 until nobody changes group.

</div>


```python
shoppers = load_data("supermarket_customers.csv")
shoppers.head()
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
      <th>customer_id</th>
      <th>annual_spend_npr</th>
      <th>visits_per_month</th>
      <th>age</th>
      <th>avg_basket_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>C-4000</td>
      <td>88300.0</td>
      <td>11.1</td>
      <td>27.0</td>
      <td>660.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>C-4001</td>
      <td>54700.0</td>
      <td>1.4</td>
      <td>57.0</td>
      <td>3260.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>C-4002</td>
      <td>404800.0</td>
      <td>4.5</td>
      <td>60.0</td>
      <td>7500.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>C-4003</td>
      <td>105300.0</td>
      <td>9.6</td>
      <td>21.0</td>
      <td>910.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>C-4004</td>
      <td>325000.0</td>
      <td>6.3</td>
      <td>42.0</td>
      <td>4300.0</td>
    </tr>
  </tbody>
</table>
</div>



Notice: there is **no label column**. Nobody told us the answer. That is what makes this unsupervised.


```python
seg_features = ["annual_spend_npr", "visits_per_month", "age"]

seg_scaler = StandardScaler()
S = seg_scaler.fit_transform(shoppers[seg_features])   # scale: spend in lakhs vs visits in single digits!
print("Scaled data shape:", S.shape)
```

    Scaled data shape: (320, 3)


### C1. Choosing k (how many groups): the elbow method

We try k = 1 to 8 and measure **inertia**: how spread out people are around their group centre. Lower is tighter. More groups always lower it, so we look for the "**elbow**" where adding another group stops helping much.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: how many microbus routes?</p>

One microbus for the whole valley: everybody walks far. Two routes: much better. Five: better still. At some point, adding another route barely shortens anyone's walk. That point is the elbow.

</div>


```python
from sklearn.cluster import KMeans

ks = range(1, 9)
inertias = []
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(S)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 4.5))
plt.plot(list(ks), inertias, marker="o")
plt.title("Elbow plot: the curve flattens after about 4 groups")
plt.xlabel("k (number of groups)")
plt.ylabel("Inertia (lower = tighter groups)")
plt.grid(alpha=0.3)
plt.show()
```


    
![png](12_supervised_unsupervised_files/12_supervised_unsupervised_57_0.png)
    


### C2. Second opinion: the silhouette score

The **silhouette score** (from −1 to 1) asks every customer: "*Are you much closer to your own group than to the next-nearest group?*" Higher is better; above 0.5 is good separation.


```python
from sklearn.metrics import silhouette_score

for k in range(2, 9):
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(S)
    print(f"k = {k}: silhouette = {silhouette_score(S, labels):.3f}")
```

    k = 2: silhouette = 0.430
    k = 3: silhouette = 0.553
    k = 4: silhouette = 0.526


    k = 5: silhouette = 0.455


    k = 6: silhouette = 0.413


    k = 7: silhouette = 0.382
    k = 8: silhouette = 0.355


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Combining the evidence (this is what "justify k" means)</p>

- The **elbow** bends around k = 3–4; after 4 the curve is nearly flat.
- The **silhouette** is highest at k = 3, with k = 4 very close behind (both above 0.5).
- **Business sense:** with k = 3, two groups that need very different offers (middle-aged loyal families and young daily snackers) get merged. With k = 4 each group gets a clear, different marketing action.

So we choose **k = 4**: well supported by the elbow, a good silhouette, and useful for the business. Writing all three reasons is a strong justification.

</div>

### C3. Fit k = 4 and profile the segments


```python
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
shoppers["segment"] = kmeans.fit_predict(S)
shoppers["segment"].value_counts().sort_index()
```




    segment
    0    120
    1     70
    2     38
    3     92
    Name: count, dtype: int64




```python
# The average customer in each segment: this is where the insight lives
profile = shoppers.groupby("segment")[seg_features + ["avg_basket_npr"]].mean().round(0)
profile["customers"] = shoppers["segment"].value_counts()
profile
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
      <th>annual_spend_npr</th>
      <th>visits_per_month</th>
      <th>age</th>
      <th>avg_basket_npr</th>
      <th>customers</th>
    </tr>
    <tr>
      <th>segment</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>40269.0</td>
      <td>2.0</td>
      <td>45.0</td>
      <td>1805.0</td>
      <td>120</td>
    </tr>
    <tr>
      <th>1</th>
      <td>91109.0</td>
      <td>12.0</td>
      <td>25.0</td>
      <td>652.0</td>
      <td>70</td>
    </tr>
    <tr>
      <th>2</th>
      <td>465168.0</td>
      <td>4.0</td>
      <td>50.0</td>
      <td>11512.0</td>
      <td>38</td>
    </tr>
    <tr>
      <th>3</th>
      <td>178160.0</td>
      <td>8.0</td>
      <td>37.0</td>
      <td>1888.0</td>
      <td>92</td>
    </tr>
  </tbody>
</table>
</div>



Now **we** name the groups by reading the profile table. Group numbers are arbitrary, so we sort the segments from lowest to highest annual spend and name them in that order.


```python
names_low_to_high = ["Occasional shoppers", "Daily snackers", "Loyal families", "Dashain bulk buyers"]
order = profile["annual_spend_npr"].sort_values().index          # segments sorted by spend
segment_names = dict(zip(order, names_low_to_high))

shoppers["segment_name"] = shoppers["segment"].map(segment_names)
profile.rename(index=segment_names)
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
      <th>annual_spend_npr</th>
      <th>visits_per_month</th>
      <th>age</th>
      <th>avg_basket_npr</th>
      <th>customers</th>
    </tr>
    <tr>
      <th>segment</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Occasional shoppers</th>
      <td>40269.0</td>
      <td>2.0</td>
      <td>45.0</td>
      <td>1805.0</td>
      <td>120</td>
    </tr>
    <tr>
      <th>Daily snackers</th>
      <td>91109.0</td>
      <td>12.0</td>
      <td>25.0</td>
      <td>652.0</td>
      <td>70</td>
    </tr>
    <tr>
      <th>Dashain bulk buyers</th>
      <td>465168.0</td>
      <td>4.0</td>
      <td>50.0</td>
      <td>11512.0</td>
      <td>38</td>
    </tr>
    <tr>
      <th>Loyal families</th>
      <td>178160.0</td>
      <td>8.0</td>
      <td>37.0</td>
      <td>1888.0</td>
      <td>92</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(9, 5.5))
for name, group in shoppers.groupby("segment_name"):
    plt.scatter(group["visits_per_month"], group["annual_spend_npr"] / 1000, label=name, alpha=0.7)
plt.title("Supermarket customer segments found by K-Means (k = 4)")
plt.xlabel("Visits per month")
plt.ylabel("Annual spend (NPR thousands)")
plt.legend(title="Segment")
plt.grid(alpha=0.3)
plt.show()
```


    
![png](12_supervised_unsupervised_files/12_supervised_unsupervised_66_0.png)
    


### C4. From segments to business actions

| Segment | Who they look like | Business action |
|---|---|---|
| 🛍️ **Dashain bulk buyers** | Older, few visits, very large baskets | Pre-Dashain bulk packs, free home delivery, an early-booking SMS |
| 👨‍👩‍👧 **Loyal families** | Middle-aged, about 8 visits a month, steady spending | Loyalty points, weekly family-combo offers |
| 🍜 **Daily snackers** | Young, visit very often, small baskets | eSewa/Khalti cashback on small buys, snacks near the counter |
| 🚶 **Occasional shoppers** | Rare visits, low spend | "Come back" coupon, find out what brings them to a competitor |

### ✍️ Your turn

Rerun the segmentation with **k = 3**. Which two segments get merged? Would that be worse for the marketing team?


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
shoppers["seg3"] = km3.fit_predict(S)
print(pd.crosstab(shoppers["segment_name"], shoppers["seg3"]))
```

The crosstab shows which of today's four segments land in the same k = 3 group. Almost all the **Loyal families** join the **Daily snackers**, so one marketing message would have to fit both middle-aged families doing weekly shopping and young people buying snacks. That is less useful.

</details>

## Part D — Responsible interpretation

A model output is not the truth. It is a **careful guess** with limits.

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Limitations to state in every report</p>

- **Synthetic data:** today's datasets are made up for practice. Real data will be messier.
- **Correlation is not causation:** cold days *go with* more jhol momo sales. Making the shop colder will not sell more momo!
- **Small data:** 800 loans and 365 days are small. Results could change with more data.
- **Missing clues:** we don't know family emergencies, remittance delays or rainfall. The model can't see what isn't in the table.
- **Accuracy is not everything:** look at the confusion matrix, recall and the baseline too.

</div>

<div class="admonition danger" markdown="1">
<p class="admonition-title">⚖️ Ethics: privacy, fairness and a human in the loop</p>

- **Privacy:** loan data is very sensitive. Remove names and phone numbers, store it securely, and use it only for the purpose members agreed to.
- **Fairness:** check whether the model makes more mistakes for some groups (occupation, district, gender). A model that wrongly flags most farmers as "late" could block their planting loans.
- **Human in the loop:** use the model to **support** the loan committee (for example, "offer a longer term or a reminder call"), never to automatically reject someone. Members should be able to ask *why* and appeal.

</div>

Let us check fairness: is our KNN model **equally accurate** for every occupation?


```python
check = X_test.copy()
check["occupation"] = loans.loc[X_test.index, "occupation"]
check["correct"] = (final_knn.predict(X_test_s) == y_test)

(check.groupby("occupation")["correct"].mean() * 100).round(1).sort_values()
```




    occupation
    Driver               63.6
    Remittance Family    63.6
    Shop Owner           70.0
    Farmer               71.2
    Civil Servant        75.0
    Teacher              76.2
    Name: correct, dtype: float64



If one occupation has a much lower accuracy, that group bears more of the model's mistakes. With so few test members per group (Civil Servants have only about 12), these numbers are noisy, which is itself a limitation worth writing down.

## 🎲 Class activity: "Human KNN" and "Human K-Means"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (20 minutes)</p>

Clear the floor and use tape to mark two axes: **left → right = hours of sleep last night**, **back → front = cups of tea per day**. Every student stands at their own spot.

**Round 1: Human KNN (supervised, 10 min)**

1. Each student holds a card: **"Morning person ☀️"** or **"Night owl 🌙"** (this is the **label**).
2. The instructor brings in a "new student" with no card and places them in the grid.
3. Count the **3 nearest** classmates, then the **7 nearest**. Do they vote the same way? That is choosing **k**.

**Round 2: Human K-Means (unsupervised, 10 min)**

1. Everyone puts their cards **away**: no labels now.
2. Three volunteers are the **centres** (flags). Everyone walks to the nearest flag.
3. Each flag moves to the middle of their group. People switch if another flag is now closer. Repeat until nobody moves.
4. Name your groups ("Sleepy tea-lovers"?). Then try **k = 2** and **k = 5**: which felt most natural?

**Discuss:** In which round did we need the cards? That is the difference between supervised and unsupervised.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Calling KNN a "segmentation" method.** KNN classifies with labels; K-Means segments without labels.
- **Forgetting to scale** before KNN or K-Means. Big-number columns take over.
- **Fitting the scaler on all the data.** Fit on training data, then transform the test data.
- **Choosing k on the test set.** Use cross-validation (mock exams) for KNN; keep the test set for the final score.
- **Treating cluster numbers as meaningful.** "Segment 2" is not better than "Segment 0". Numbers are just names.
- **Reading coefficients as causes.** "Colder → more sales" is a pattern, not a law.

</div>


```python
# A common error on purpose: predicting with an unscaled member on a model trained on scaled data
raw_guess = final_knn.predict(new_member.values)   # forgot scaler.transform!
print("Unscaled input gives:", raw_guess, "← no error message, but the answer is meaningless!")
print("👉 Fix: always use scaler.transform(new_data) before predicting.")
```

    Unscaled input gives: [0] ← no error message, but the answer is meaningless!
    👉 Fix: always use scaler.transform(new_data) before predicting.


This is the most dangerous kind of mistake: Python does not complain at all.

## ✅ Quick quiz

**1.** What does k mean in KNN, and what does it mean in K-Means?

<details markdown="1">
<summary>👀 Answer</summary>

In **KNN**, k is how many nearest neighbours **vote** on the label. In **K-Means**, k is how many **groups** to create.

</details>

**2.** Why do we scale data before KNN?

<details markdown="1">
<summary>👀 Answer</summary>

KNN uses distance. Without scaling, columns with big numbers (income in NPR) dominate columns with small numbers (late payments), like comparing marks out of 100 with marks out of 25.

</details>

**3.** A model has high accuracy but low recall for "Late". What does that mean for the sahakari?

<details markdown="1">
<summary>👀 Answer</summary>

It misses many members who will actually pay late (false negatives). The cooperative would be surprised by late payments it could have prepared for.

</details>

**4.** The regression coefficient for `is_festival` is about 44. Explain it to a momo shop owner.

<details markdown="1">
<summary>👀 Answer</summary>

"On a festival day you sell about 44 more plates of jhol momo than on a normal day with the same weather, so prepare extra dough and filling."

</details>

**5.** Name two pieces of evidence you can use to justify k in K-Means.

<details markdown="1">
<summary>👀 Answer</summary>

The **elbow plot** (where the inertia curve flattens) and the **silhouette score** (higher is better), plus **business sense** (are the groups different enough to act on?).

</details>

## 📝 Assignment connection: Project "Modelling" (5%)

<div class="admonition fix" markdown="1">
<p class="admonition-title">🛠️ Reminder: corrected assignment wording</p>

Where the printed brief says "**KNN segmentation**", do a **K-Means** segmentation and justify k with the **elbow method** and **silhouette score**. If you also use KNN, use it as a **classifier** and justify its k with a **k-vs-accuracy plot**.

</div>

Use this checklist, which follows the rubric:

- [ ] **Model selection (15%)**: choose classification **or** regression and explain why it fits your question ("will it happen?" vs "how much?").
- [ ] **Model development (15%)**: features and label named, train/test split, scaling where needed, code commented.
- [ ] **Evaluation metric (15%)**: a suitable metric (accuracy + confusion matrix + recall for classification; MAE + R² for regression) **and** a baseline.
- [ ] **Segmentation (15%)**: **K-Means** on scaled features, profile table, named segments, a coloured scatter plot.
- [ ] **Justification of k (10%)**: elbow plot + silhouette scores + one business reason (and the k-vs-accuracy plot if you used KNN).
- [ ] **Insights (15%)**: a **4–5 sentence interpretation** in plain English: what the model says and what the business should do.
- [ ] **Limitations & ethics (10%)**: data limits, correlation vs causation, privacy, fairness, human in the loop.
- [ ] **Documentation (5%)**: Markdown headings, a "What this tells us:" sentence after each output.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 A 4–5 sentence interpretation template</p>

1. "We built a ___ model to predict ___ using ___."
2. "On unseen test data it achieved ___ (compared with a baseline of ___)."
3. "The strongest clues were ___, which means ___."
4. "K-Means found ___ customer segments; the most valuable is ___, and we recommend ___."
5. "These results are limited by ___, so a human should ___."

</div>

## 📚 Go further

- **Data Preparation for Machine Learning**, pp. 86–96 (scaling and preparing features).
- Course Reader: **Module 09** Classification (pp. 296–312) and Regression (pp. 313–327); **Module 10** Clustering (pp. 328–349).
- [scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html) and [Clustering](https://scikit-learn.org/stable/modules/clustering.html#k-means) (official user guide).
- [StatQuest: K-means clustering (video)](https://www.youtube.com/watch?v=4b5d3muPQmA): a friendly, clear explanation.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| KNN | Classify a new case by a vote of its k most similar past cases |
| K-Means | Group rows into k clusters of similar items, with no labels |
| Scaling (StandardScaler) | Put every column on the same scale so none dominates |
| Confusion matrix | Table of correct guesses, false alarms and misses |
| Precision | When the model says "yes", how often it is right |
| Recall | Of all the real "yes" cases, how many the model caught |
| Cross-validation | Several mock exams cut from the training data |
| Linear regression | Predicts a number by adding up weighted clues |
| Coefficient | How much the prediction changes per one-unit change in a clue |
| MAE | Average size of the prediction error, in the original units |
| R² | Share of the ups and downs the model explains (0 to 1) |
| Inertia | How tightly packed the clusters are (lower = tighter) |
| Elbow method | Choosing k where adding more clusters stops helping much |
| Silhouette score | How well separated the clusters are (−1 to 1, higher is better) |
| Segment | A named group of similar customers |
