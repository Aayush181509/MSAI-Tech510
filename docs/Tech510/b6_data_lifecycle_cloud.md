# Bonus — The Data Lifecycle, Data Ecosystem & Cloud

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/b6_data_lifecycle_cloud.ipynb)

**Big idea:** Every number in a dataset has a life story: it is born, collected, stored, cleaned, analysed, shown, acted on and finally archived or deleted. Many different people and tools, often in the cloud, look after it along the way.

<div class="admonition note" markdown="1">
<p class="admonition-title">📌 Bonus topic</p>

This is a **bonus / reference page**. It supports **CLO1** (real-world applications, the data lifecycle and cloud computing) and **CLO2** (the data ecosystem and the analyst's tasks, skills and tools). Read it early in the course for the "big picture", and come back to it when you write the introduction of your project report.

</div>

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this page you can:

- Describe the **eight stages of the data lifecycle** using a real example.
- Name the main **roles in the data ecosystem** and the skills and tools each one uses.
- Tell **structured, semi-structured and unstructured** data apart, and load JSON into pandas.
- Explain **cloud computing** and **IaaS / PaaS / SaaS** in plain words.
- Explain the basics of **data governance, quality and privacy**, including Nepal's context.

</div>

🧭 **Where we are:** This is the "why and where" behind everything else in the course. The other sessions teach the *how*.

## ▶️ Setup


```python
# ▶️ SETUP — just run this cell (Shift + Enter). No need to understand it yet.
import os
import json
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


## 1. The data lifecycle: the life of one eSewa payment

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 The story</p>

It is a cold evening in Chitlang. **Sunita** pays her NPR 1,240 NEA electricity bill with eSewa on her phone. Let's follow that single payment through its whole life.

</div>

| # | Stage | What happens to Sunita's payment |
|---|---|---|
| 1 | **Generate** | She taps "Pay". A new record is born: amount, time, biller, wallet ID. |
| 2 | **Collect** | The app sends the record to eSewa's servers, along with millions of others that day. |
| 3 | **Store** | It is saved in a database (and backed up), often in a data centre or the cloud. |
| 4 | **Clean** | Engineers fix problems: duplicate taps, missing fields, different date formats. |
| 5 | **Analyse** | Analysts ask questions: "How many electricity bills were paid in Makwanpur in Poush? Which hour is busiest?" |
| 6 | **Visualise** | The results become charts and dashboards for managers. |
| 7 | **Act** | Decisions are made: add server capacity at month-end, offer cashback for NEA payments, flag unusual transactions as possible fraud. |
| 8 | **Archive / delete** | After the legally required period, old records are moved to cheap long-term storage or securely deleted. |

Let's draw it as a flow diagram with matplotlib.


```python
stages = ["Generate", "Collect", "Store", "Clean", "Analyse", "Visualise", "Act", "Archive/Delete"]
examples = ["tap 'Pay'", "sent to server", "database", "fix duplicates",
            "busiest hour?", "dashboard", "add servers", "after N years"]
colours = ["#4C72B0", "#4C72B0", "#55A868", "#55A868", "#C44E52", "#C44E52", "#8172B2", "#8C8C8C"]

fig, ax = plt.subplots(figsize=(12, 4))
for i, (stage, example, colour) in enumerate(zip(stages, examples, colours)):
    row, col = divmod(i, 4)                     # 2 rows of 4 boxes
    x = col if row == 0 else 3 - col            # second row goes right-to-left (a loop)
    y = 1 - row
    ax.add_patch(plt.Rectangle((x * 3, y * 2), 2.2, 1.2, color=colour, alpha=0.85))
    ax.text(x * 3 + 1.1, y * 2 + 0.75, f"{i + 1}. {stage}", ha="center", va="center",
            color="white", fontsize=11, fontweight="bold")
    ax.text(x * 3 + 1.1, y * 2 + 0.3, example, ha="center", va="center", color="white", fontsize=9)

# Arrows between the boxes
arrow = dict(arrowstyle="->", lw=2, color="black")
for col in range(3):
    ax.annotate("", xy=(col * 3 + 3, 2.6), xytext=(col * 3 + 2.2, 2.6), arrowprops=arrow)
    ax.annotate("", xy=(col * 3 + 2.2, 0.6), xytext=(col * 3 + 3, 0.6), arrowprops=arrow)
ax.annotate("", xy=(10.1, 1.2), xytext=(10.1, 2.0), arrowprops=arrow)

ax.set_xlim(-0.3, 11.5)
ax.set_ylim(-0.3, 3.5)
ax.axis("off")
ax.set_title("The data lifecycle: the life of one eSewa payment", fontsize=13)
plt.show()
```


    
![png](b6_data_lifecycle_cloud_files/b6_data_lifecycle_cloud_4_0.png)
    


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Think about it</p>

In this course, which stages do **you** practise? (Hint: Session 1.3 is all about one stage, Module 2 about two others, and Module 3 helps with "act".)

</div>

<details markdown="1">
<summary>👀 Show answer</summary>

Mostly **Clean** (Session 1.3), **Analyse** and **Visualise** (Modules 1–2), and **Act** through predictive models (Module 3). The bonus page on web scraping and APIs covers **Collect**.

</details>

## 2. The data ecosystem: who does what?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: a busy restaurant kitchen in Thamel</p>

- The **data engineer** is the person who builds the **water pipes, gas lines and store room**, and makes sure fresh vegetables arrive every morning. Without them, nobody can cook.
- The **data analyst** is the **cook** who takes the ingredients and prepares clear, tasty dishes (reports and charts) for today's customers.
- The **data scientist** is the **head chef who invents new recipes**: experiments, predictions, "what will customers order next Dashain?"
- The **ML engineer** takes the head chef's best recipe and turns it into a **reliable process** that can serve 1,000 plates a day without mistakes.
- The **BI developer** designs the **menu board and the order screen**: the dashboards managers look at every day.

</div>

| Role | Main tasks | Key skills | Typical tools |
|---|---|---|---|
| **Data engineer** | Build pipelines, databases, data warehouses | SQL, Python, cloud, ETL | Airflow, Spark, PostgreSQL, AWS/Azure/GCP |
| **Data analyst** | Clean data, answer business questions, report | Excel, SQL, Python (pandas), charts, communication | Excel, pandas, Power BI, Tableau |
| **Data scientist** | Statistics, experiments, predictive models | Python, statistics, machine learning | scikit-learn, Jupyter, pandas |
| **ML engineer** | Put models into real products and keep them running | Software engineering, ML, cloud | Docker, MLflow, cloud ML services |
| **BI developer** | Build and maintain company dashboards and data models | SQL, data modelling, DAX, design | Power BI, Tableau, Looker Studio |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 This course trains the data analyst</p>

The **data analyst** role is the centre of TECH 510: Python, SQL, cleaning, EDA, charts, dashboards and a first taste of prediction. It is also the most common entry-level data job in Nepal's banks, telecoms, NGOs and tech companies.

</div>

## 3. Types of data: structured, semi-structured, unstructured

| Type | What it looks like | Example |
|---|---|---|
| **Structured** | Neat rows and columns, every row has the same fields | Our `wallet_invoices.csv`, a bank statement, an Excel sheet |
| **Semi-structured** | Labelled, but flexible; fields can be nested or missing | **JSON** from an API, an app's settings, an email's header |
| **Unstructured** | No fixed format | Photos, voice notes, WhatsApp messages, guest reviews, CCTV video |

Structured data is ready for pandas:


```python
invoices = load_data("wallet_invoices.csv")
invoices.head(3)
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
      <th>invoice_id</th>
      <th>date</th>
      <th>customer</th>
      <th>city</th>
      <th>category</th>
      <th>payment_method</th>
      <th>amount_npr</th>
      <th>status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1024</td>
      <td>2025-01-01</td>
      <td>Dipesh Shrestha</td>
      <td>Pokhara</td>
      <td>Mobile Recharge</td>
      <td>eSewa</td>
      <td>680.0</td>
      <td>Paid</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1358</td>
      <td>2025-01-03</td>
      <td>Dipesh Joshi</td>
      <td>Kathmandu</td>
      <td>Mobile Recharge</td>
      <td>Bank Transfer</td>
      <td>360.0</td>
      <td>Late</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1123</td>
      <td>2025-01-04</td>
      <td>Bikash Bhandari</td>
      <td>Pokhara</td>
      <td>Hotel Booking</td>
      <td>Cash</td>
      <td>7000.0</td>
      <td>Paid</td>
    </tr>
  </tbody>
</table>
</div>



**Semi-structured** data, like **JSON**, uses labels (keys) and values, and can have things nested inside other things. Here is what a wallet app might send for two payments:


```python
payments_json = """
[
  {"txn_id": "T001", "amount": 1240, "biller": {"name": "NEA", "type": "Electricity"},
   "tags": ["bill", "monthly"]},
  {"txn_id": "T002", "amount": 499, "biller": {"name": "Ncell", "type": "Mobile Recharge"},
   "tags": ["recharge"]}
]
"""

payments = json.loads(payments_json)    # text -> Python list of dictionaries
print(type(payments), "with", len(payments), "payments")
print(payments[0]["biller"]["name"])
```

    <class 'list'> with 2 payments
    NEA



```python
# pd.json_normalize flattens nested labels into columns like "biller.name"
pd.json_normalize(payments)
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
      <th>txn_id</th>
      <th>amount</th>
      <th>tags</th>
      <th>biller.name</th>
      <th>biller.type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>T001</td>
      <td>1240</td>
      <td>[bill, monthly]</td>
      <td>NEA</td>
      <td>Electricity</td>
    </tr>
    <tr>
      <th>1</th>
      <td>T002</td>
      <td>499</td>
      <td>[recharge]</td>
      <td>Ncell</td>
      <td>Mobile Recharge</td>
    </tr>
  </tbody>
</table>
</div>



**Unstructured** data, like guest reviews, needs extra work before analysis. A very simple first step is counting words:


```python
reviews = [
    "Beautiful view of Kulekhani, very friendly host!",
    "Room was cold at night but the food was amazing.",
    "Friendly family, amazing dal bhat, will come again.",
]
words = pd.Series(" ".join(reviews).lower().replace(",", "").replace(".", "").replace("!", "").split())
words.value_counts().head(5)
```




    friendly     2
    was          2
    amazing      2
    beautiful    1
    view         1
    Name: count, dtype: int64



### ✍️ Your turn

Here is the JSON for a Chitlang homestay booking. Load it with `json.loads` and turn it into a one-row DataFrame with `pd.json_normalize`. Which column names appear?


```python
booking_json = '{"booking_id": "CH-9001", "guest": {"origin": "Kathmandu Valley", "count": 2}, "room": "Deluxe", "nights": 2}'

# ✍️ Write your code below


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
booking = json.loads(booking_json)
pd.json_normalize(booking)
```

The columns are `booking_id`, `room`, `nights`, `guest.origin` and `guest.count`.

</details>

## 4. Cloud computing in plain words

**Cloud computing** means using someone else's computers (servers in big data centres) over the internet, and paying only for what you use, instead of buying and maintaining your own.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: buying vs renting a microbus</p>

You start a tour business taking guests from Kathmandu to Chitlang.

- **Buy a microbus:** a big payment upfront, and you pay for servicing, insurance and parking even on days it sits empty. That is **owning your own servers**.
- **Rent a microbus only on busy weekends and Dashain:** you pay for what you use, and the owner handles repairs. If 50 guests come, you rent three. That is **the cloud**.

</div>

### IaaS, PaaS, SaaS: the dal bhat version

| Model | Dal bhat version | You manage | The provider manages | Examples |
|---|---|---|---|---|
| **On-premises** | Grow the rice, buy the gas, cook everything at home | Everything | Nothing | A bank's own server room |
| **IaaS** (Infrastructure as a Service) | **Rent a kitchen**: stove and gas provided, you bring ingredients and cook | Software, data, apps | Buildings, servers, network | AWS EC2, Azure Virtual Machines, Google Compute Engine |
| **PaaS** (Platform as a Service) | **Buy a meal kit**: rice, dal and spices measured out, you just cook | Your code and data | Servers *and* the software platform | Google Colab, Streamlit Community Cloud, Azure App Service |
| **SaaS** (Software as a Service) | **Eat at a bhojanalaya**: sit down, the dal bhat is served | Just your data and settings | Everything else | Gmail, Google Drive, Power BI service, eSewa's merchant portal |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 You are already using the cloud</p>

- **Google Colab** runs your Python code on Google's computers, not your laptop. That is why it works even on a cheap Chromebook.
- **Google Drive** and **OneDrive** store your files in data centres.
- The big three cloud providers are **AWS** (Amazon), **Microsoft Azure** and **Google Cloud Platform (GCP)**.
- **Google BigQuery** offers free **public datasets** (weather, Wikipedia, COVID-19 and more) that you can query with SQL in the browser.

</div>


```python
# Is THIS notebook running in the cloud? Let's check.
import platform
import sys

in_colab = "google.colab" in sys.modules
print("Running in Google Colab (cloud)?", in_colab)
print("Operating system of the computer running this code:", platform.system())
# Colab says "Linux" (a Google server). A Mac says "Darwin", a Windows laptop says "Windows".
```

    Running in Google Colab (cloud)? False
    Operating system of the computer running this code: Darwin


### Nepal context

Nepal has a growing number of **local data centres** (for example, run by telecom companies, internet service providers and the government's own data centre), and many Nepali companies also use international cloud providers. Banks and government bodies often have rules about **where** certain data may be stored, so "which cloud and which country?" is an important question, not just "how cheap?".

## 5. Data governance, quality and privacy

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the sahakari's rules</p>

A **sahakari** (cooperative) doesn't just keep money; it has **rules**: who can open the safe, who signs the ledger, how mistakes are corrected, how long records are kept. **Data governance** is the same idea for data: clear rules about who owns it, who may see or change it, how good it must be and how long it is kept.

</div>

**Data quality** has a few simple dimensions. We can check them in code:

| Dimension | Question | Quick pandas check |
|---|---|---|
| **Completeness** | Is anything missing? | `df.isna().sum()` |
| **Uniqueness** | Are there duplicates? | `df.duplicated().sum()` |
| **Validity** | Are values allowed/sensible? | `df["amount"] < 0` |
| **Consistency** | Is the same thing written the same way? | `df["city"].unique()` |
| **Timeliness** | Is the data up to date? | `df["date"].max()` |


```python
# A quick quality report for the messy invoices from Session 1.3
messy = load_data("wallet_invoices_messy.csv")

print("Rows               :", len(messy))
print("Missing values     :", messy.isna().sum().sum())
print("Duplicate rows     :", messy.duplicated().sum())
print("Different city spellings:", messy["city"].nunique(), "->", sorted(messy["city"].unique())[:6], "...")
```

    Rows               : 425
    Missing values     : 47
    Duplicate rows     : 25
    Different city spellings: 14 -> [' Kathmandu ', 'Bhaktapur', 'Biratnagar', 'Chitlang', 'Hetauda', 'KTM'] ...


<div class="admonition danger" markdown="1">
<p class="admonition-title">🚨 Privacy basics</p>

- **Personal data** is anything that identifies a person: name, phone number, citizenship number, address, photo, account number.
- In Nepal, the **Individual Privacy Act, 2075 (2018)** recognises the right to privacy of personal information and sets rules for how it may be collected, used and shared. Organisations such as banks also follow sector rules from their regulators. (Read the official text for details; this page only gives the general idea.)
- Good habits: **collect only what you need**, **ask for consent**, **anonymise** before analysis or sharing, **limit access**, and **delete** data when it is no longer needed.

</div>

## 🎲 Class activity: "Who's who in the data team?"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (15 minutes)</p>

1. The instructor reads out tasks, one at a time. For each, students hold up a card with the role they think does it: **Engineer / Analyst / Scientist / ML Engineer / BI Developer**.
    - "Build a pipeline that copies yesterday's eSewa transactions into the warehouse every night."
    - "Make a monthly report of late loan repayments for the sahakari board."
    - "Predict which homestay guests will come back next year."
    - "Put the fraud model into the app so it checks every payment in real time."
    - "Design the Power BI dashboard the bank's branch managers open each morning."
2. Second round: for each task, which **lifecycle stage** is it? And is it **IaaS, PaaS or SaaS** if done in the cloud?
3. Discuss: which role sounds most interesting to you, and why?

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- Thinking analysis is the whole story. Most of the work is in **collecting, storing and cleaning**.
- Mixing up **data analyst** (answers today's questions) and **data scientist** (builds predictions and experiments). They overlap, but the focus differs.
- Thinking "the cloud" is a magic place. It is **someone else's computers** in a real building, with real costs and rules.
- Forgetting the last lifecycle stage. **Keeping data forever** is a privacy and security risk.

</div>

## ✅ Quick quiz

**1.** Put these lifecycle stages in order: *Visualise, Collect, Clean, Generate, Act, Store, Archive, Analyse.*

<details markdown="1">
<summary>👀 Answer</summary>

Generate → Collect → Store → Clean → Analyse → Visualise → Act → Archive/Delete.

</details>

**2.** Is a JSON reply from a weather API structured, semi-structured or unstructured? And a voice note?

<details markdown="1">
<summary>👀 Answer</summary>

JSON is **semi-structured** (labelled but flexible and nested). A voice note is **unstructured**.

</details>

**3.** Google Colab: IaaS, PaaS or SaaS? Gmail?

<details markdown="1">
<summary>👀 Answer</summary>

Colab is closest to **PaaS** (you bring code and data; Google provides the machine and the Python platform). Gmail is **SaaS** (the whole application is provided).

</details>

**4.** Name two dimensions of data quality and a pandas check for each.

<details markdown="1">
<summary>👀 Answer</summary>

For example: **completeness** → `df.isna().sum()`; **uniqueness** → `df.duplicated().sum()`; **consistency** → `df["city"].unique()`.

</details>

**5.** Who builds the "water pipes" of data in a company?

<details markdown="1">
<summary>👀 Answer</summary>

The **data engineer**.

</details>

## 📝 Use it in your project

- [ ] In your report's introduction, describe your dataset's **lifecycle**: where it was generated, how it was collected, and where it is stored.
- [ ] Say whether your data is **structured, semi-structured or unstructured**, and how you turned it into a table.
- [ ] Include a short **data quality** check (missing values, duplicates, inconsistent spellings) before analysis.
- [ ] Add a **privacy note**: what personal data exists, and how you protected or removed it.
- [ ] Mention which **role(s)** your project work resembles and which **cloud tools** you used (Colab, Drive, Streamlit Cloud).

## 📚 Go further

- [Google Cloud: What is cloud computing?](https://cloud.google.com/learn/what-is-cloud-computing) (a clear overview).
- [BigQuery public datasets](https://cloud.google.com/bigquery/public-data): free data to practise SQL on in the cloud.
- [Microsoft Learn: Introduction to data roles](https://learn.microsoft.com/en-us/training/modules/explore-core-data-concepts/) (free module on data concepts and roles).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Data lifecycle | The stages data goes through, from creation to deletion |
| Data ecosystem | All the people, tools and systems that handle data in an organisation |
| Data engineer | Builds the pipes and storage that move data around |
| Data analyst | Cleans data and answers business questions with reports and charts |
| Data scientist | Uses statistics and machine learning to predict and experiment |
| Structured data | Neat rows and columns |
| Semi-structured data | Labelled but flexible, e.g. JSON |
| Unstructured data | No fixed format: text, images, audio, video |
| JSON | A text format of labels and values, often nested |
| Cloud computing | Renting computing power and storage over the internet |
| IaaS / PaaS / SaaS | Renting the kitchen / buying a meal kit / eating at a bhojanalaya |
| Data governance | The rules about who owns, uses and protects data |
| Data quality | How complete, correct, consistent and up to date data is |
