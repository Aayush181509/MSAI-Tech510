# Bonus — Statistics in Plain English

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/b2_statistics.ipynb)

**Big idea:** Statistics is simply a set of tools for describing a pile of numbers honestly and for deciding when a difference is real and when it is just luck.

<div class="admonition note" markdown="1">
<p class="admonition-title">📌 Bonus topic</p>

This is a **bonus / reference page**. The course description promises **"statistical analysis"**, but no session is dedicated to it. Use this page alongside the **EDA sessions in Module 2 (CLO4)** and before the **predictive models in Module 3 (CLO5)**.

</div>

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this page you can:

- Describe the **centre** (mean, median, mode) and **spread** (range, IQR, standard deviation) of a column.
- Explain **percentiles**, the **normal distribution** and **why sample size matters**.
- Measure and plot a **correlation**.
- Run a simple **two-group comparison**, read a **p-value** and a **confidence interval** in plain English.
- Avoid common traps: **misleading averages** and **Simpson's paradox**.

</div>

🧭 **Where we are:** You can load, clean and plot data. This page gives you the vocabulary to *talk about* what the numbers show, with the right amount of confidence.

## ▶️ Setup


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

homestay = load_data("chitlang_homestay.csv")
momo = load_data("momo_shop_sales.csv")
school = load_data("school_results.csv").drop_duplicates()
np.random.seed(42)
print("Ready!")
```

    Ready!


## 1. The centre: mean, median and mode

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the village income</p>

Ten families live in a small village. Nine earn about NPR 25,000 a month. One family has a son working in Dubai and earns NPR 400,000.

- The **mean** (average) is pulled up by the Dubai family, so it says "the typical family earns NPR 62,400". That is not true for anyone!
- The **median** (the middle value when you line everyone up) says NPR 25,000. That describes the typical family much better.
- The **mode** is the most common value.

</div>


```python
village = pd.Series([24000, 25000, 25000, 26000, 23000, 25000, 27000, 24000, 25000, 400000])
print("Mean  :", village.mean())
print("Median:", village.median())
print("Mode  :", village.mode()[0])
```

    Mean  : 62400.0
    Median: 25000.0
    Mode  : 25000


Now on real-looking data: the total bill of Chitlang homestay bookings.


```python
bill = homestay["total_bill_npr"]
print("Mean bill  :", round(bill.mean()), "NPR")
print("Median bill:", round(bill.median()), "NPR")
print("Most common room type (mode):", homestay["room_type"].mode()[0])
```

    Mean bill  : 9278 NPR
    Median bill: 7440 NPR
    Most common room type (mode): Standard


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Which one should I use?</p>

- **Mean** when the data is roughly balanced with no huge outliers.
- **Median** when there are a few very big (or very small) values: incomes, house prices, bills.
- **Mode** for categories (most popular momo, most used payment method).

If the mean is much bigger than the median, a few big values are pulling it up.

</div>

## 2. The spread: range, IQR and standard deviation

Two momo shops can both sell 100 plates a day *on average*. One sells 98–102 every day; the other sells 20 on some days and 180 on others. Same average, very different businesses. **Spread** measures this.

| Measure | Plain meaning |
|---|---|
| **Range** | Biggest minus smallest. Easy, but one strange value ruins it. |
| **IQR** (interquartile range) | The width of the **middle half** of the data (75th percentile minus 25th percentile). Ignores extremes. |
| **Standard deviation (std)** | **How far values usually are from the average.** Small std = values huddle close to the mean. |


```python
plates = momo[momo["momo_type"] == "Buff"]["plates_sold"]

print("Average plates/day :", round(plates.mean(), 1))
print("Range              :", plates.max() - plates.min())
print("IQR                :", plates.quantile(0.75) - plates.quantile(0.25))
print("Standard deviation :", round(plates.std(), 1))
```

    Average plates/day : 137.0
    Range              : 112
    IQR                : 26.0
    Standard deviation : 20.1


**What this tells us:** on a typical day the buff momo sales are within about one standard deviation (roughly ±20 plates) of the average.

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

Which momo type do you think has the **biggest spread** in daily plates sold? Hint: jhol momo sales depend a lot on the weather.

</div>


```python
momo.groupby("momo_type")["plates_sold"].agg(["mean", "std"]).round(1)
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
      <th>mean</th>
      <th>std</th>
    </tr>
    <tr>
      <th>momo_type</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Buff</th>
      <td>137.0</td>
      <td>20.1</td>
    </tr>
    <tr>
      <th>Chicken</th>
      <td>105.5</td>
      <td>19.4</td>
    </tr>
    <tr>
      <th>Jhol</th>
      <td>97.0</td>
      <td>25.8</td>
    </tr>
    <tr>
      <th>Veg</th>
      <td>75.4</td>
      <td>20.4</td>
    </tr>
  </tbody>
</table>
</div>



## 3. Percentiles: where do you stand?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: SEE results</p>

If someone says "I am in the **90th percentile** of SEE results", it means they scored **higher than 90% of students**. It does not mean they scored 90 marks. A percentile tells you your **position in the line**, not your score.

The **median** is just the 50th percentile: half are below, half are above.

</div>


```python
math = school["math_score"]
for p in [10, 25, 50, 75, 90]:
    print(f"{p}th percentile of math scores: {math.quantile(p / 100):.0f}")
```

    10th percentile of math scores: 47
    25th percentile of math scores: 55
    50th percentile of math scores: 65
    75th percentile of math scores: 75
    90th percentile of math scores: 83



```python
# What percentile is a student who scored 70?
score = 70
pct_below = (math < score).mean() * 100
print(f"A score of {score} is higher than {pct_below:.0f}% of students.")
```

    A score of 70 is higher than 61% of students.


### ✍️ Your turn

What is the 90th percentile of `price_per_night_npr` in the homestay data? In one sentence, what does that number mean for a guest?


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
print(homestay["price_per_night_npr"].quantile(0.90))
```

90% of bookings paid **less than** this price per night; only the top 10% paid more.

</details>

## 4. The normal distribution: the "bell curve"

Measure the height of 1,000 students. Most are near the average, fewer are very short or very tall, and the shape looks like a **bell**. This shape is called the **normal distribution** and it appears everywhere: heights, exam errors, the weight of a packet of Wai Wai.


```python
# 1,000 made-up student heights (cm): average 162, standard deviation 8
heights = np.random.normal(loc=162, scale=8, size=1000)

plt.figure(figsize=(8, 4))
plt.hist(heights, bins=30, color="#4C72B0", edgecolor="white")
plt.axvline(heights.mean(), color="red", linestyle="--", label="mean")
plt.title("Heights of 1,000 students: a bell shape")
plt.xlabel("Height (cm)")
plt.ylabel("Number of students")
plt.legend()
plt.show()
```


    
![png](b2_statistics_files/b2_statistics_19_0.png)
    


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 The 68–95–99.7 rule</p>

For data shaped like a bell:

- about **68%** of values are within **1 std** of the mean,
- about **95%** within **2 std**,
- about **99.7%** within **3 std**.

So a student taller than 162 + 3 × 8 = 186 cm is *very* rare.

</div>


```python
within_1 = ((heights > 162 - 8) & (heights < 162 + 8)).mean() * 100
within_2 = ((heights > 162 - 16) & (heights < 162 + 16)).mean() * 100
print(f"Within 1 std: {within_1:.1f}%   Within 2 std: {within_2:.1f}%")
```

    Within 1 std: 69.8%   Within 2 std: 95.9%


## 5. Sampling: tasting the dal

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: tasting the dal</p>

To check the salt in a big pot of dal, you don't drink the whole pot. You **stir it** and taste **one spoon**. That spoon is a **sample**; the pot is the **population**.

- If you don't stir (a **biased** sample), you might taste only the salty top.
- One drop is not enough; a full spoon gives a better idea. **Bigger samples give more reliable answers.**

</div>

Let's treat all 700 homestay bookings as "the pot" and taste samples of different sizes.


```python
true_mean = homestay["price_per_night_npr"].mean()
print("True average price (the whole pot):", round(true_mean), "NPR")

for n in [5, 30, 200]:
    sample = homestay["price_per_night_npr"].sample(n, random_state=42)
    print(f"Sample of {n:3d} bookings -> average {sample.mean():.0f} NPR")
```

    True average price (the whole pot): 4061 NPR
    Sample of   5 bookings -> average 3224 NPR
    Sample of  30 bookings -> average 3510 NPR
    Sample of 200 bookings -> average 4008 NPR



```python
# Repeat the tasting 500 times for each spoon size and see how much the answers jump around
plt.figure(figsize=(8, 4))
for n in [5, 30, 200]:
    means = [homestay["price_per_night_npr"].sample(n).mean() for _ in range(500)]
    plt.hist(means, bins=30, alpha=0.6, label=f"sample size {n}")
plt.axvline(true_mean, color="black", linestyle="--", label="true average")
plt.title("Bigger samples give answers closer to the truth")
plt.xlabel("Sample average price per night (NPR)")
plt.ylabel("How often")
plt.legend()
plt.show()
```


    
![png](b2_statistics_files/b2_statistics_24_0.png)
    


**What this tells us:** with only 5 bookings your guess can be off by more than a thousand rupees. With 200 bookings, your guess is almost always close.

## 6. Correlation: do two things move together?

**Correlation** (written *r*) is a number from **−1 to +1**:

- **+1**: when one goes up, the other always goes up (more study hours → higher marks).
- **0**: no straight-line relationship.
- **−1**: when one goes up, the other always goes down (higher temperature → fewer bowls of jhol momo).


```python
r = school["study_hours_per_day"].corr(school["math_score"])
print("Correlation between study hours and math score:", round(r, 2))

plt.figure(figsize=(7, 4))
plt.scatter(school["study_hours_per_day"], school["math_score"], alpha=0.5)
plt.title(f"More study hours, higher math scores (r = {r:.2f})")
plt.xlabel("Study hours per day")
plt.ylabel("Math score (out of 100)")
plt.show()
```

    Correlation between study hours and math score: 0.7



    
![png](b2_statistics_files/b2_statistics_27_1.png)
    


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

Will the correlation between **temperature** and **jhol momo plates sold** be positive or negative?

</div>


```python
jhol = momo[momo["momo_type"] == "Jhol"]
print("Temperature vs jhol plates:", round(jhol["temperature_c"].corr(jhol["plates_sold"]), 2))
```

    Temperature vs jhol plates: -0.67


<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Correlation is not causation</p>

In summer, both **ice cream sales** and **drowning accidents** go up. Ice cream does not cause drowning; hot weather causes both. Always ask: *is there a hidden third thing?*

</div>

## 7. Is the difference real? A gentle hypothesis test

**Question:** does the momo shop really sell more on weekends (Friday and Saturday), or could the difference just be luck?


```python
# Total plates per day (all momo types together)
daily = momo.groupby(["date", "is_weekend"], as_index=False)["plates_sold"].sum()
weekend = daily[daily["is_weekend"]]["plates_sold"]
weekday = daily[~daily["is_weekend"]]["plates_sold"]

print("Average on weekends:", round(weekend.mean()), "plates")
print("Average on weekdays:", round(weekday.mean()), "plates")
print("Difference         :", round(weekend.mean() - weekday.mean()), "plates")
```

    Average on weekends:

     480 plates
    Average on weekdays: 389 plates
    Difference         : 91 plates


<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the suspicious coin at Dashain</p>

Your cousin tosses a coin during Dashain card games and gets heads 3 times in a row. Suspicious? Not really, that happens by luck quite often. Heads **20 times in a row**? Now you're sure the coin is unfair.

A hypothesis test asks: **"If there were really no difference, how surprising would my result be?"**

</div>

### The p-value without jargon

The **p-value** is the answer to that question: *the chance of seeing a difference at least this big if, in truth, weekends and weekdays were the same.*

- **Small p-value** (common rule: below 0.05) → "this would be very surprising by luck alone, so the difference is probably real".
- **Big p-value** → "luck could easily explain it; we can't claim a real difference".

We'll use `scipy` if it is installed (it is in Colab). If not, we do a **permutation test** with NumPy: shuffle the "weekend" labels many times and see how often luck alone produces a difference this big.


```python
try:
    from scipy import stats
    t_stat, p_value = stats.ttest_ind(weekend, weekday, equal_var=False)
    print("Using scipy's t-test.")
except ImportError:
    # Fallback: permutation test written with NumPy
    print("scipy not found, using a permutation test instead.")
    observed = weekend.mean() - weekday.mean()
    values = daily["plates_sold"].to_numpy()
    n_weekend = len(weekend)
    rng = np.random.default_rng(42)
    count = 0
    for _ in range(5000):
        shuffled = rng.permutation(values)
        diff = shuffled[:n_weekend].mean() - shuffled[n_weekend:].mean()
        if abs(diff) >= abs(observed):
            count += 1
    p_value = count / 5000

print("p-value:", p_value)
```

    Using scipy's t-test.
    p-value: 1.155065752837931e-31


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Reading a number like 1.2e-31</p>

Python writes very small numbers in **scientific notation**. `e-31` means "move the decimal point 31 places to the left", so `1.2e-31` is 0.000...00012 with 30 zeros after the point. In plain words: **practically zero**.

</div>


```python
# The permutation idea, shown as a picture (runs with NumPy only)
rng = np.random.default_rng(42)
values = daily["plates_sold"].to_numpy()
n_weekend = len(weekend)
fake_diffs = []
for _ in range(2000):
    shuffled = rng.permutation(values)
    fake_diffs.append(shuffled[:n_weekend].mean() - shuffled[n_weekend:].mean())

plt.figure(figsize=(8, 4))
plt.hist(fake_diffs, bins=40, color="grey", label="differences from pure luck (shuffled)")
plt.axvline(weekend.mean() - weekday.mean(), color="red", linewidth=2, label="real difference")
plt.title("The real weekend difference is far outside what luck produces")
plt.xlabel("Weekend minus weekday average (plates)")
plt.ylabel("How often")
plt.legend()
plt.show()
```


    
![png](b2_statistics_files/b2_statistics_36_0.png)
    


**What this tells us:** the p-value is tiny and the red line is far away from the grey "luck" pile, so the weekend boost is real, not a fluke.

## 8. Confidence intervals with the bootstrap

The average homestay rating in our data is about 4.2. But that is from *our* sample of guests. If we collected another year of data, would it be 4.1? 4.3? A **confidence interval** gives a range of believable values.

The **bootstrap** is a simple trick: re-sample our own data (with replacement) thousands of times, compute the average each time, and look at the middle 95% of those averages.


```python
ratings = homestay["rating"].dropna().to_numpy()
rng = np.random.default_rng(42)

boot_means = []
for _ in range(5000):
    resample = rng.choice(ratings, size=len(ratings), replace=True)
    boot_means.append(resample.mean())

low, high = np.percentile(boot_means, [2.5, 97.5])
print(f"Average rating: {ratings.mean():.2f}")
print(f"95% confidence interval: {low:.2f} to {high:.2f}")
```

    Average rating: 4.16
    95% confidence interval: 4.12 to 4.19


**In plain English:** "Our best guess for the average guest rating is about 4.2 stars, and we are fairly confident the true average is between these two numbers."

### ✍️ Your turn

Use the same bootstrap code to find a 95% confidence interval for the average **nights** per booking.


```python
# ✍️ Write your code below
# Hint: copy the cell above and change "rating" to "nights"


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
nights = homestay["nights"].to_numpy()
boot = [rng.choice(nights, size=len(nights), replace=True).mean() for _ in range(5000)]
print(np.percentile(boot, [2.5, 97.5]))
```

</details>

## 9. Common statistical traps

**Trap 1: misleading averages.** We saw it with the village income. Whenever you report an average of money, also look at the median.

**Trap 2: Simpson's paradox.** A trend can **flip** when you split data into groups. Here is a small made-up example of two microbus drivers and their on-time record.


```python
trips = pd.DataFrame({
    "driver":  ["Hari", "Hari", "Sagar", "Sagar"],
    "route":   ["Easy (city)", "Hard (hill)", "Easy (city)", "Hard (hill)"],
    "trips":   [80, 20, 20, 80],
    "on_time": [72, 10, 19, 44],
})
trips["on_time_%"] = (trips["on_time"] / trips["trips"] * 100).round()
trips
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
      <th>driver</th>
      <th>route</th>
      <th>trips</th>
      <th>on_time</th>
      <th>on_time_%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Hari</td>
      <td>Easy (city)</td>
      <td>80</td>
      <td>72</td>
      <td>90.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Hari</td>
      <td>Hard (hill)</td>
      <td>20</td>
      <td>10</td>
      <td>50.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Sagar</td>
      <td>Easy (city)</td>
      <td>20</td>
      <td>19</td>
      <td>95.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sagar</td>
      <td>Hard (hill)</td>
      <td>80</td>
      <td>44</td>
      <td>55.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
overall = trips.groupby("driver")[["trips", "on_time"]].sum()
overall["on_time_%"] = (overall["on_time"] / overall["trips"] * 100).round()
overall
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
      <th>trips</th>
      <th>on_time</th>
      <th>on_time_%</th>
    </tr>
    <tr>
      <th>driver</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Hari</th>
      <td>100</td>
      <td>82</td>
      <td>82.0</td>
    </tr>
    <tr>
      <th>Sagar</th>
      <td>100</td>
      <td>63</td>
      <td>63.0</td>
    </tr>
  </tbody>
</table>
</div>



**What this tells us:** Sagar is more punctual on **both** routes, yet Hari looks better overall, because Hari mostly drives the easy city route. Always check whether a hidden group (here, the route) is mixing things up.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Other traps to remember</p>

- **Tiny samples:** "3 out of 4 guests loved it!" is 75%, but only 4 people.
- **Cherry-picking:** showing only the months that support your story.
- **Correlation ≠ causation** (section 6).

</div>

## 🎲 Class activity: "Guess the average"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. Every student writes on a slip how many **cups of chiya** they drank yesterday.
2. **Sample of 3:** one student picks 3 slips at random and calculates the average. Write it on the board.
3. **Sample of 10:** repeat with 10 slips.
4. **Population:** now calculate the average of **all** slips.
5. Discuss: which sample was closer to the true average? Was anyone's single slip an **outlier**? Is the mean or the median better for this class?

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- Reporting only the **mean** for money data. Add the median.
- Thinking the **90th percentile** means "90 marks".
- Saying "p < 0.05 proves it". It only says the result would be surprising by luck alone. It does not say the difference is *big* or *important*.
- Treating a **correlation** as proof that one thing causes the other.
- Drawing conclusions from a **tiny or biased sample** (an un-stirred pot of dal).

</div>

## ✅ Quick quiz

**1.** Household incomes in a ward: mean NPR 80,000, median NPR 30,000. What does that suggest?

<details markdown="1">
<summary>👀 Answer</summary>

A few very rich households pull the mean up. The median (NPR 30,000) better describes a typical household.

</details>

**2.** In one sentence, what is standard deviation?

<details markdown="1">
<summary>👀 Answer</summary>

How far values usually are from the average.

</details>

**3.** A test comparing Khalti and eSewa average payments gives p = 0.40. What do you conclude?

<details markdown="1">
<summary>👀 Answer</summary>

A difference this size could easily happen by luck, so we cannot claim a real difference between them.

</details>

**4.** Why taste the dal after stirring?

<details markdown="1">
<summary>👀 Answer</summary>

So the sample is **representative** (not biased). An unstirred spoon may come only from the salty top.

</details>

## 📝 Use it in your project

- [ ] For each key number column, report **mean, median and std**, and say which centre you trust more and why.
- [ ] Add at least one **correlation** with a scatter plot, and a sentence on whether it could be causation.
- [ ] If you compare two groups (weekend vs weekday, Khalti vs eSewa), report the **difference, a p-value or confidence interval**, and a plain-English sentence.
- [ ] Mention your **sample size** and any reason the sample might be biased.

## 📚 Go further

- [Seeing Theory](https://seeing-theory.brown.edu/): beautiful interactive visual introduction to probability and statistics.
- [Khan Academy: Statistics and probability](https://www.khanacademy.org/math/statistics-probability) (free videos).
- [StatQuest with Josh Starmer (YouTube)](https://www.youtube.com/c/joshstarmer): very clear, friendly explanations of p-values, std and more.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Mean / median / mode | Average / middle value / most common value |
| Outlier | A value far away from the rest |
| Standard deviation | How far values usually are from the average |
| IQR | Width of the middle half of the data |
| Percentile | Your position in the line: the % of values below you |
| Normal distribution | The bell-shaped curve |
| Sample / population | The spoon of dal / the whole pot |
| Correlation (r) | How strongly two things move together, from −1 to +1 |
| p-value | Chance of a result this big if there were really no difference |
| Confidence interval | A range of believable values for the true number |
| Bootstrap | Re-sampling your own data many times to measure uncertainty |
