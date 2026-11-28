# Session 1.1 — Introduction to Python & Basic Programming

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/01_python_basics.ipynb)

**Big idea:** A computer program is just a very patient helper that follows your instructions exactly. Today you learn to give it simple instructions in Python: remember things, do maths, make decisions and repeat work.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- **Tell apart** AI, Machine Learning, Data Science and Data Analytics, and describe the analyst's role in business, finance, healthcare and education.
- **Write basic Python programs** using variables, data types, operators, conditionals (`if`) and loops.
- **Create a simple decision-making program**, such as a bill calculator or a loan eligibility checker.

</div>

🧭 **Where we are:** This is the very first session of the course, so no experience is needed. Next session we use Python's two most famous data toolboxes, NumPy and Pandas, to work with whole tables of data.

## ▶️ Setup

Today we don't need any datasets or toolboxes. Click the code cell below and press **Shift + Enter** to check that Python is working. (Section 2 explains Colab in more detail.)


```python
# ▶️ SETUP — just run this cell (Shift + Enter).
import sys
print("Python is ready! Version:", sys.version.split()[0])
```

    Python is ready! Version: 3.12.13


## 1. AI, ML, Data Science and Data Analytics: what is the difference?

People use these four words as if they mean the same thing. They don't, but they are related, like boxes inside boxes.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the nested circles</p>

Think of Nepal's government structure: **Nepal** contains **provinces**, a province contains **districts**, and a district contains **municipalities**. Each one sits inside a bigger one.

- **Artificial Intelligence (AI)** is the biggest circle: any computer system that does something we would call "smart" (understanding speech, playing chess, recognising faces).
- **Machine Learning (ML)** sits inside AI: computers that **learn patterns from examples** instead of being told every rule.
- **Data Science (DS)** overlaps with ML: the whole craft of collecting, cleaning, analysing and modelling data, often using ML.
- **Data Analytics (DA)** sits inside Data Science: looking at data to **answer business questions** and explain what happened and why. This is where this course starts.

</div>

| Term | Simple question it answers | Nepal example |
|---|---|---|
| **AI** | "Can the computer act smart?" | A chatbot on a bank's website that answers in Nepali |
| **Machine Learning** | "Can the computer learn from past examples?" | **eSewa fraud alerts**: the system learns what normal payments look like and flags strange ones |
| **Data Science** | "Can we build a data product?" | **Daraz recommendations**: "people who bought this also bought..." |
| **Data Analytics** | "What happened, and why?" | **NRB reports** on remittance trends; a **hospital** counting patients per ward per month to plan staff |

### The analyst's role in different fields

A **data analyst** is like a detective with a spreadsheet. They turn raw records into clear answers for decision makers.

- **Business:** Which momo flavour sells best in winter? Should the shop open on Saturdays?
- **Finance:** Which sahakari members are paying their loans late? How much did digital wallet payments grow this year?
- **Healthcare:** Which months have the most dengue cases? Are hospital records complete?
- **Education:** Do students who attend more classes get better SEE results?

### The data lifecycle in one paragraph

Every analytics project follows roughly the same journey. First you **ask a question** (for example, "Why are weekday homestay bookings low?"). Then you **collect data** (booking records, surveys), **clean it** (fix spelling, remove duplicates), **explore and analyse it** (totals, averages, charts), **share the story** with the people who need it, and finally **act** on it. Then new questions appear, and the cycle starts again. In this course you will practise every step of that cycle.

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Think about it</p>

When Khalti sends you a notification saying "Unusual login detected", is that AI, Machine Learning, Data Analytics, or more than one? (Answer: it is ML, which is part of AI. An analyst might later count how many such alerts happened each month.)

</div>

## 2. How to use Google Colab

**Google Colab** is a free website where you can write and run Python in your browser. Nothing to install, and it works on any laptop.

A notebook is made of **cells**:

- **Text cells** (like this one) hold explanations.
- **Code cells** hold Python. Click inside one and press **Shift + Enter** to run it. The result appears just below.

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Colab survival kit</p>

- **Run a cell:** click it and press **Shift + Enter** (or the ▶️ button on its left).
- **Run everything:** menu **Runtime → Run all**.
- **Something feels stuck or broken?** Menu **Runtime → Restart session**, then run the cells again from the top.
- **Save your own copy:** menu **File → Save a copy in Drive**. Otherwise your changes may be lost.
- Cells remember things **in the order you ran them**, not the order on the page. When in doubt, run from the top.

</div>

## 3. Your first instruction: `print()`

`print()` tells Python to **show something on the screen**. Text goes inside quotation marks.


```python
print("Namaste, Chitlang!")
print("Welcome to TECH 510")
```

    Namaste, Chitlang!
    Welcome to TECH 510



```python
# Python can also do maths and print the answer
print(250 + 180)
```

    430


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

What is the difference between `print("5 + 3")` and `print(5 + 3)`? Guess, then run.

</div>


```python
print("5 + 3")   # inside quotes = text, printed as it is
print(5 + 3)     # no quotes = maths, Python calculates it
```

    5 + 3
    8


The `#` sign starts a **comment**: a note for humans. Python ignores everything after `#` on that line.

## 4. Variables: labelled dabbas

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

In every Nepali kitchen there are steel **dabbas** (containers) with labels: "chini", "chiya patti", "dal". You put something inside, and later you find it again by reading the label.

A **variable** is a labelled dabba in the computer's memory. `sugar_kg = 5` means: *take a dabba, write `sugar_kg` on it, and put 5 inside.*

</div>


```python
shop_name = "Didi ko Momo Pasal"
plates_sold = 120
price_per_plate = 150

print(shop_name)
print(plates_sold * price_per_plate)
```

    Didi ko Momo Pasal
    18000


You can **change** what is inside a dabba. The newest value replaces the old one.


```python
plates_sold = 120
plates_sold = plates_sold + 30   # 30 more plates sold in the evening
print(plates_sold)
```

    150


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Naming rules</p>

- Use lowercase words joined by underscores: `monthly_income`, `bill_amount`.
- No spaces, and don't start with a number: `2nd_bill` ❌, `bill_2` ✅.
- Choose names that explain themselves: `x = 120` is unclear, `plates_sold = 120` is clear.

</div>

## 5. Data types: what kind of thing is in the dabba?

| Type | Meaning | Example |
|---|---|---|
| `int` | whole number (integer) | `plates = 120` |
| `float` | number with a decimal point | `price = 152.5` |
| `str` | text (string), always in quotes | `city = "Pokhara"` |
| `bool` | True or False (yes/no) | `is_paid = True` |


```python
guests = 4                 # int
room_rate = 3500.0         # float
homestay = "Chitlang Hill View"   # str
breakfast_included = True  # bool

print(type(guests), type(room_rate), type(homestay), type(breakfast_included))
```

    <class 'int'> <class 'float'> <class 'str'> <class 'bool'>


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

What will `"10" + "5"` give? And `10 + 5`?

</div>


```python
print("10" + "5")   # text + text = joined together (like writing side by side)
print(10 + 5)       # number + number = added
```

    105
    15


Mixing text and numbers gives an error. Errors are normal, so let's see one on purpose and read it calmly:


```python
try:
    total = "Bill: " + 500       # text + number
except TypeError as error:
    print("TypeError:", error)
    print("👉 Fix: turn the number into text with str(500), or use an f-string (see below)")
```

    TypeError: can only concatenate str (not "int") to str
    👉 Fix: turn the number into text with str(500), or use an f-string (see below)


Converting between types:


```python
amount_text = "1200"           # e.g. a number typed into a form arrives as text
amount = int(amount_text)      # convert text -> whole number
print(amount + 300)
print(float("99.5"), str(42))
```

    1500
    99.5 42


## 6. Maths operators

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `+` | add | `500 + 250` | `750` |
| `-` | subtract | `1000 - 350` | `650` |
| `*` | multiply | `12 * 150` | `1800` |
| `/` | divide | `1000 / 4` | `250.0` |
| `//` | whole-number divide | `1000 // 300` | `3` |
| `%` | remainder | `1000 % 300` | `100` |
| `**` | power | `1.1 ** 2` | `1.21` |


```python
# Splitting a microbus fare among friends
total_fare = 1000
friends = 3

print("Each pays    :", total_fare / friends)
print("Whole rupees :", total_fare // friends)
print("Left over    :", total_fare % friends)
```

    Each pays    : 333.3333333333333
    Whole rupees : 333
    Left over    : 1



```python
# Simple interest on a sahakari savings deposit
principal = 50000      # NPR
rate = 0.08            # 8% per year
years = 2
interest = principal * rate * years
print("Interest earned:", interest, "NPR")
```

    Interest earned: 8000.0 NPR


### f-strings: neat sentences with numbers inside

Put an `f` before the quotes and write variables inside `{ }`. Python fills them in.


```python
name = "Sita"
balance = 12450.75
print(f"Namaste {name}, your eSewa balance is NPR {balance}")
print(f"Rounded: NPR {balance:,.0f}")   # :,.0f = comma separators, no decimals
```

    Namaste Sita, your eSewa balance is NPR 12450.75
    Rounded: NPR 12,451


### ✍️ Your turn

A chiya stall sells **85 cups** today at **NPR 25** each. Milk and sugar cost **NPR 900**. Store these in variables and print an f-string like `Profit today: NPR 1225`.


```python
# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
cups = 85
price = 25
cost = 900
profit = cups * price - cost
print(f"Profit today: NPR {profit}")
```

</details>

## 7. Comparisons: asking yes/no questions

A comparison always gives a `bool`: `True` or `False`.

| Operator | Meaning |
|---|---|
| `==` | equal to (two equals signs!) |
| `!=` | not equal to |
| `>` / `<` | greater / less than |
| `>=` / `<=` | greater or equal / less or equal |


```python
see_gpa = 3.2
print(see_gpa >= 2.0)          # Did the student qualify for Grade 11 science? (example rule)
print(see_gpa == 4.0)          # Perfect score?
print("Khalti" != "eSewa")
```

    True
    False
    True


You can combine questions with `and`, `or`, `not`:


```python
age = 22
has_citizenship = True
print(age >= 18 and has_citizenship)   # both must be True
print(age < 18 or has_citizenship)     # at least one must be True
```

    True
    True


## 8. Making decisions: `if`, `elif`, `else`

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

A microbus conductor decides the fare: *"If you are a student, pay less. Else if you are a senior citizen, pay even less. Otherwise, pay the full fare."* Python's `if / elif / else` works exactly like that conductor.

</div>


```python
passenger = "student"

if passenger == "student":
    fare = 30
elif passenger == "senior":
    fare = 25
else:
    fare = 40

print(f"Fare: NPR {fare}")
```

    Fare: NPR 30


<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Two important rules</p>

1. Every `if`, `elif` and `else` line ends with a **colon** `:`.
2. The lines "inside" must be **indented** (pushed right by 4 spaces). Indentation is how Python knows which lines belong to the decision.

</div>

### A decision program: electricity bill slabs

NEA charges a different rate depending on how many units (kWh) you use. The rates below are **simplified for teaching**, not the official tariff.

| Units used | Rate per unit |
|---|---|
| 0 – 20 | NPR 3 |
| 21 – 50 | NPR 7 |
| 51 – 150 | NPR 9 |
| above 150 | NPR 11 |

<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

A house used **75 units**. Which slab will the program choose? What will the bill be? (Simple version: the whole bill uses one rate.)

</div>


```python
units = 75

if units <= 20:
    rate = 3
elif units <= 50:
    rate = 7
elif units <= 150:
    rate = 9
else:
    rate = 11

bill = units * rate
print(f"Units: {units} | Rate: NPR {rate}/unit | Bill: NPR {bill}")
```

    Units: 75 | Rate: NPR 9/unit | Bill: NPR 675


Python checks the conditions **from top to bottom** and stops at the first one that is `True`. That is why `units <= 50` does not also need `units > 20`.

### ✍️ Your turn

Write a program for SEE grades. Given `marks = 78`, print:

- `"A+"` if marks are 90 or more,
- `"A"` if 80 or more,
- `"B+"` if 70 or more,
- `"Needs improvement"` otherwise.


```python
# ✍️ Write your code below
marks = 78


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
marks = 78
if marks >= 90:
    print("A+")
elif marks >= 80:
    print("A")
elif marks >= 70:
    print("B+")
else:
    print("Needs improvement")
```

</details>

## 9. Lists: a whole row of values

A **list** holds many values in order, inside square brackets `[ ]`. Think of a row of momo plates on the counter.


```python
momo_types = ["Buff", "Chicken", "Veg", "Jhol"]
daily_sales = [120, 95, 60, 80]

print(momo_types)
print("First item :", momo_types[0])    # counting starts at 0!
print("Last item  :", momo_types[-1])
print("How many   :", len(momo_types))
```

    ['Buff', 'Chicken', 'Veg', 'Jhol']
    First item : Buff
    Last item  : Jhol
    How many   : 4



```python
daily_sales.append(45)           # add "Paneer" sales at the end
print(daily_sales)
print("Total plates:", sum(daily_sales), "| Best:", max(daily_sales))
```

    [120, 95, 60, 80, 45]
    Total plates: 400 | Best: 120


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Why does counting start at 0?</p>

Think of floors in a building in Kathmandu: the **ground floor** is floor 0, then the first floor, then the second. Python counts list positions the same way.

</div>

## 10. `for` loops: repeat for every item

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy</p>

During Tihar, you put **tika on every sibling**, one by one. You don't write separate instructions for each sibling; you say "for each sibling, put tika". A `for` loop is the same: *for each item in the list, do this.*

</div>


```python
siblings = ["Didi", "Bhai", "Bahini"]
for person in siblings:
    print(f"Tika for {person} 🌼")
```

    Tika for Didi 🌼
    Tika for Bhai 🌼
    Tika for Bahini 🌼



```python
# Add 13% VAT to every bill
bills = [500, 1200, 850]
for bill in bills:
    with_vat = bill * 1.13
    print(f"Bill {bill} -> with VAT {with_vat:.2f}")
```

    Bill 500 -> with VAT 565.00
    Bill 1200 -> with VAT 1356.00
    Bill 850 -> with VAT 960.50



```python
# Loops + decisions together: label each SEE score
scores = [92, 67, 45, 81]
for score in scores:
    if score >= 80:
        print(score, "Excellent")
    elif score >= 50:
        print(score, "Good")
    else:
        print(score, "Needs support")
```

    92 Excellent
    67 Good
    45 Needs support
    81 Excellent



```python
# Counting with range(): range(1, 6) gives 1, 2, 3, 4, 5
for day in range(1, 6):
    print("Day", day, "of the strawberry season")
```

    Day 1 of the strawberry season
    Day 2 of the strawberry season
    Day 3 of the strawberry season
    Day 4 of the strawberry season
    Day 5 of the strawberry season


### ✍️ Your turn

You have homestay guest counts for a week: `[4, 2, 6, 3, 8, 10, 5]`. Use a `for` loop to add them up into a variable `total`, and print how many days had **more than 5** guests.


```python
# ✍️ Write your code below
guests = [4, 2, 6, 3, 8, 10, 5]


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
guests = [4, 2, 6, 3, 8, 10, 5]
total = 0
busy_days = 0
for g in guests:
    total = total + g
    if g > 5:
        busy_days = busy_days + 1
print("Total guests:", total)
print("Busy days   :", busy_days)
```

</details>

## 11. `while` loops: repeat until something changes

A `while` loop keeps going **as long as** a condition is `True`. Like saving in a piggy bank until you have enough for a phone.


```python
savings = 0
month = 0
phone_price = 25000

while savings < phone_price:
    savings = savings + 4000      # save NPR 4000 every month
    month = month + 1

print(f"You can buy the phone after {month} months (savings: NPR {savings})")
```

    You can buy the phone after 7 months (savings: NPR 28000)


<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ The never-ending loop</p>

If you forget to change the value inside a `while` loop (for example, you forget `savings = savings + 4000`), the condition stays `True` forever and the cell never finishes. In Colab, press the ⏹️ stop button or use **Runtime → Interrupt execution**.

</div>

## 12. Asking the user for input

`input()` lets a program ask a question and wait for the user to type an answer. It always gives back **text**, so convert numbers with `int()` or `float()`.

This course website runs the notebooks automatically, so nobody is there to type. That is why this code is **shown, not run**. Copy it into a Colab cell to try it yourself:

```py
name = input("What is your name? ")
units = int(input("How many electricity units did you use? "))
print(f"Namaste {name}, you used {units} units.")
```

In the rest of this notebook we simply write the values in variables instead.

## 13. Mini project: Momo shop bill calculator 🥟

Let's combine everything: variables, lists, loops, decisions and f-strings. A customer at a momo shop orders several plates. The rules:

- **10% discount** if the food total is NPR 1,000 or more.
- **13% VAT** on the amount after discount.
- Students get **NPR 50 off** at the end.


```python
# The order: each item is [momo type, plates, price per plate]
order = [
    ["Buff steam", 2, 160],
    ["Chicken jhol", 1, 200],
    ["Veg fried", 3, 150],
]
is_student = True
```


```python
# Step 1: add up the food
food_total = 0
for item in order:
    name, plates, price = item           # unpack the three values
    line_total = plates * price
    food_total = food_total + line_total
    print(f"{name:14s} {plates} x {price} = NPR {line_total}")
print("Food total:", food_total)
```

    Buff steam     2 x 160 = NPR 320
    Chicken jhol   1 x 200 = NPR 200
    Veg fried      3 x 150 = NPR 450
    Food total: 970



```python
# Step 2: decisions
if food_total >= 1000:
    discount = food_total * 0.10
else:
    discount = 0

after_discount = food_total - discount
vat = after_discount * 0.13
final_bill = after_discount + vat

if is_student:
    final_bill = final_bill - 50

print(f"Discount : NPR {discount:.0f}")
print(f"VAT 13%  : NPR {vat:.0f}")
print(f"PAY      : NPR {final_bill:.0f}")
```

    Discount : NPR 0
    VAT 13%  : NPR 126
    PAY      : NPR 1046


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Notice something?</p>

The food total was NPR 970, just **below** NPR 1,000, so the customer got **no discount**. Change the Veg fried plates from 3 to 4 and run both cells again. Does the customer now pay more or less than before? This is how analysts test business rules.

</div>

### ✍️ Your turn: Loan eligibility checker

A sahakari gives a loan only if **all** these are true:

- age is between 21 and 60,
- monthly income is at least NPR 25,000,
- the person has **fewer than 2** previous late payments.

If eligible, the maximum loan is **10 × monthly income**. Write a program that prints either `"Eligible, maximum loan NPR ..."` or `"Not eligible"` with a reason.


```python
# ✍️ Write your code below
age = 34
monthly_income = 40000
late_payments = 1


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
age = 34
monthly_income = 40000
late_payments = 1

if age < 21 or age > 60:
    print("Not eligible: age must be between 21 and 60")
elif monthly_income < 25000:
    print("Not eligible: income is below NPR 25,000")
elif late_payments >= 2:
    print("Not eligible: too many late payments")
else:
    max_loan = monthly_income * 10
    print(f"Eligible, maximum loan NPR {max_loan:,}")
```

Try changing `age`, `monthly_income` and `late_payments` to test every path. Testing each branch is a habit of good programmers.

</details>

## 🎲 Class activity: "Be the Python"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (10 minutes)</p>

1. One student is **the computer**. They may only do *exactly* what is written, nothing more.
2. Other students write instructions on paper for a task, like "make a cup of chiya" or "calculate the bill for 3 plates of momo".
3. The "computer" follows the instructions **literally**. (If the instruction says "pour water" but not "into the pan", water goes on the floor 😄.)
4. Discuss: which instructions were missing? Where did we need an `if` ("if the milk is boiling...") or a loop ("stir until golden")?

**Lesson:** programming is about being precise. The computer is not clever; it is obedient.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **`=` vs `==`:** `=` puts a value in a dabba, `==` asks "are these equal?"
- **Missing colon** after `if`, `elif`, `else`, `for`, `while` → `SyntaxError`.
- **Wrong indentation** → `IndentationError`. Keep inner lines pushed right by 4 spaces.
- **Text vs number:** `"500" + 100` fails. Convert with `int("500")`.
- **Capitals matter:** `Print("hi")` ❌, `print("hi")` ✅. `Name` and `name` are different variables.
- **Running cells out of order:** if a variable "doesn't exist", run the cells above it first.

</div>

## ✅ Quick quiz

**1.** eSewa's system flags a payment of NPR 2 lakh at 3 a.m. from a new phone as "suspicious". Is that Data Analytics or Machine Learning?

<details markdown="1">
<summary>👀 Answer</summary>

**Machine Learning** (part of AI): the system learned from past transactions what "normal" looks like. A data analyst might later report *how many* alerts there were each month and how many were real fraud.

</details>

**2.** What type is each value: `25`, `25.0`, `"25"`, `False`?

<details markdown="1">
<summary>👀 Answer</summary>

`int`, `float`, `str`, `bool`.

</details>

**3.** What does this print?

```py
units = 20
if units <= 20:
    print("Slab 1")
elif units <= 50:
    print("Slab 2")
```

<details markdown="1">
<summary>👀 Answer</summary>

`Slab 1`. Python stops at the first condition that is `True`, and `20 <= 20` is `True`.

</details>

**4.** When would you use a `while` loop instead of a `for` loop?

<details markdown="1">
<summary>👀 Answer</summary>

Use `for` when you know **what to go through** (every item in a list). Use `while` when you repeat **until a condition changes** and you don't know in advance how many times (for example, saving until you reach a target).

</details>

## 📝 Assignment connection: Discussion "Everyday AI Around Us"

**Task (choose one):**

- **Option A:** Identify **3 AI or digital systems in Nepal's financial sector**, for example eSewa/Khalti, IRD online tax e-filing, mobile banking or ConnectIPS. For each, discuss whether it **augments** (helps) or **replaces** human work, and its impact on **efficiency, accuracy and customer service**.
- **Option B:** Describe **3 apps you use** that contain AI (for example Daraz, Google Maps, TikTok, Pathao), what the AI does, and how it affects you.

Then **reply to at least 2 classmates** with thoughtful responses.

### Planning template (copy and fill in)

```py
SYSTEM 1: ______________________ (who uses it? what does it do?)
  - Where is the AI / data?  ________________________________
  - Augment or replace?      ________ because ________________
  - Efficiency:   ___________   Accuracy: ___________   Service: ___________
  - One risk or limitation:  ________________________________

SYSTEM 2: ... (same questions)
SYSTEM 3: ... (same questions)

MY CONCLUSION (2–3 sentences): Overall, AI in Nepal's finance sector mostly ______ because ______.
```

### Good vs weak peer reply

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Example peer replies</p>

**Weak:** "Nice post, I agree with you." (No new idea, no question, no evidence.)

**Good:** "Interesting point that eSewa's fraud alerts *augment* staff rather than replace them. I'd add that the alerts also improve **accuracy**, because a person can't check thousands of transactions per minute. But what happens to customers in rural areas with weak internet? Do you think the alerts could block genuine payments more often for them?"

A good reply **adds something new**, **connects** to the course ideas (augment/replace, efficiency, accuracy), and **asks a question** to continue the discussion.

</div>

### Checklist mapped to the rubric

- [ ] **Engagement (25%):** post on time, cover all 3 systems/apps, and take part across the week.
- [ ] **Quality of contribution (25%):** specific Nepali examples, a clear augment-vs-replace argument, effects on efficiency, accuracy and service.
- [ ] **Peer interaction (25%):** at least 2 replies that add ideas and ask questions (see the example above).
- [ ] **Professionalism (25%):** respectful tone, clear writing, correct spelling, cite any sources you used.

## 📚 Go further

- Course Reader: **Module 00** (pp. 1–15) and **Module 01 – Python Basics** (pp. 16–54).
- [The official Python tutorial](https://docs.python.org/3/tutorial/): sections 3 and 4 match today's session.
- [Welcome to Colab](https://colab.research.google.com/notebooks/intro.ipynb): Google's short tour of notebooks.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| AI | Computer systems that do "smart" tasks |
| Machine Learning | Computers learning patterns from examples |
| Data Analytics | Using data to answer "what happened and why?" |
| Cell | One box in a notebook: text or code |
| Variable | A labelled dabba that stores a value |
| Data type | The kind of value: `int`, `float`, `str`, `bool` |
| Operator | A symbol that does something: `+`, `*`, `==`, `>` |
| Conditional | An `if / elif / else` decision |
| List | An ordered collection of values in `[ ]` |
| Loop | Repeating instructions (`for` each item, `while` a condition is true) |
| f-string | Text with `{variables}` filled in, written `f"..."` |
