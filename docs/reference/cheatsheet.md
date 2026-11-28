# Cheat Sheet

One page of the code you'll use most. Print it and keep it next to your laptop. 🖨️

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("file.csv")          # or pd.read_excel("file.xlsx")
```

## First look at any dataset

| Goal | Code |
|---|---|
| First / last rows | `df.head()` · `df.tail()` |
| Size (rows, columns) | `df.shape` |
| Columns, types, blanks | `df.info()` |
| Quick statistics | `df.describe()` |
| Column names | `df.columns` |
| Count each category | `df["col"].value_counts()` |
| Number of unique values | `df.nunique()` |

## Selecting & filtering

```python
df["amount"]                               # one column
df[["customer", "amount"]]                 # several columns (double brackets!)
df[df["status"] == "Late"]                 # filter rows
df[(df["city"] == "Pokhara") & (df["amount"] > 5000)]   # AND  → &
df[(df["city"] == "Pokhara") | (df["city"] == "Chitlang")]  # OR → |
df[df["method"].isin(["eSewa", "Khalti"])] # one of a list
df.sort_values("amount", ascending=False)  # sort
```

## Summaries

```python
df["amount"].sum()  .mean()  .median()  .min()  .max()  .std()
df.groupby("city")["amount"].sum()
df.groupby("city")["amount"].agg(["count", "sum", "mean"])
pd.crosstab(df["city"], df["status"])
df.pivot_table(index="month", columns="category", values="amount", aggfunc="sum")
```

## Cleaning

```python
df.isna().sum()                                  # count blanks per column
df.duplicated().sum()                            # count duplicate rows
df = df.drop_duplicates()
df["city"] = df["city"].str.strip().str.title()  # " kathmandu " → "Kathmandu"
df["city"] = df["city"].replace({"Ktm": "Kathmandu"})
df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace("Rs.", "").str.replace(",", ""), errors="coerce")
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")  # one known format
# Mixed formats? Parse each known format separately, then combine (see Session 1.3):
# d1 = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
# d2 = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
# df["date"] = d1.fillna(d2)
df["amount"] = df["amount"].fillna(df["amount"].median())
df = df.dropna(subset=["customer"])
df = df.rename(columns={"amt": "amount"})
```

## New columns (feature engineering)

```python
df["month"] = df["date"].dt.month
df["is_weekend"] = df["date"].dt.day_of_week.isin([4, 5])   # Fri & Sat in Nepal
df["price_per_guest"] = df["total"] / df["guests"]
df["size"] = pd.cut(df["amount"], bins=[0, 1000, 5000, np.inf], labels=["Small", "Medium", "Large"])
```

## Which chart?

| Your question | Chart | Matplotlib | Seaborn |
|---|---|---|---|
| Compare categories | Bar | `ax.bar` / `ax.barh` | `sns.barplot`, `sns.countplot` |
| Trend over time | Line | `ax.plot` | `sns.lineplot` |
| Distribution | Histogram / box | `ax.hist`, `ax.boxplot` | `sns.histplot`, `sns.boxplot` |
| Relationship | Scatter | `ax.scatter` | `sns.scatterplot` |
| Many correlations | Heatmap | — | `sns.heatmap(df.corr(numeric_only=True), annot=True)` |

```python
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x, y)
ax.set_title("Weekend bookings bring the most revenue")   # title = the finding
ax.set_xlabel("Day")
ax.set_ylabel("Revenue (NPR)")
plt.show()
```

## Machine learning (scikit-learn)

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score

X = df[["income", "age"]]      # features (clues)
y = df["repaid_late"]          # label (answer)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X_train)
model = KNeighborsClassifier(n_neighbors=5).fit(scaler.transform(X_train), y_train)
print(accuracy_score(y_test, model.predict(scaler.transform(X_test))))

km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(StandardScaler().fit_transform(X))
df["segment"] = km.labels_
```

| Problem type | Question | Algorithm examples | Metric |
|---|---|---|---|
| Regression | How much? | Linear regression | MAE, R² |
| Classification | Will it happen? / Which class? | KNN, logistic regression, decision tree | Accuracy, precision, recall |
| Clustering | What groups exist? | K-Means | Elbow, silhouette |

## SQL ↔ Pandas

| SQL | Pandas |
|---|---|
| `SELECT a, b FROM t` | `t[["a", "b"]]` |
| `WHERE x > 5` | `t[t["x"] > 5]` |
| `ORDER BY x DESC` | `t.sort_values("x", ascending=False)` |
| `GROUP BY c` + `SUM(x)` | `t.groupby("c")["x"].sum()` |
| `JOIN u ON t.k = u.k` | `t.merge(u, on="k")` |
| `LIMIT 5` | `t.head(5)` |
