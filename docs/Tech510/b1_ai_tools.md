# Bonus: AI Assistants for Data Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/b1_ai_tools.ipynb)

AI assistants such as ChatGPT, Claude, Gemini and Copilot make good study partners. They write code quickly and explain errors patiently, but they can also be wrong while sounding completely sure. Your job is to ask clearly, check what comes back, and keep other people's private data out of them.

<div class="admonition note" markdown="1">
<p class="admonition-title">Bonus topic</p>

This is a reference page, not one of the printed sessions, and nothing on it is graded by itself. It supports the Module 1 theme "Emerging AI Tools" and CLO2 (the analyst's tasks, skills and tools). Come back to it whenever you're working on a lab or your project.

</div>

<div class="admonition note" markdown="1">
<p class="admonition-title">Learning goals</p>

By the end of this page you can:

- Write a clear prompt using the role + context + task + format pattern.
- Use AI to explain code and error messages in plain language.
- Verify AI-generated pandas code against a manual calculation.
- Recognise made-up column names, confident wrong numbers and privacy leaks, and anonymise data before sharing it.
- Use AI honestly in your coursework: say that you used it, and stay responsible for the result.

</div>

You already know how to load and filter data with pandas from Session 1.2. Here we look at how AI tools can speed that work up without you losing control of it.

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

invoices = load_data("wallet_invoices.csv")
print("Ready:", invoices.shape[0], "invoices loaded.")
```

    Ready: 600 invoices loaded.


## 1. The main AI assistants

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way</p>

An AI assistant is like a clever senior dai or didi in your hostel who has read every textbook. They'll answer at 2 a.m. and never get tired of your questions. But sometimes they answer from memory without checking, and they sound just as sure when they're wrong. You'd still check their answer before writing it in an exam.

</div>

| Tool | Where you find it | Good for |
|---|---|---|
| **ChatGPT** (OpenAI) | chatgpt.com, phone app | Explaining ideas, writing code, brainstorming |
| **Claude** (Anthropic) | claude.ai, phone app | Long explanations, reading long documents, careful code |
| **Gemini** (Google) | gemini.google.com | General questions, Google ecosystem |
| **Gemini in Colab** | The Gemini / "Generate" button in a Colab cell | Writing and fixing code inside your notebook |
| **GitHub Copilot** | VS Code and other code editors | Auto-completing code as you type |

All of them have free tiers, and everything on this page works with any of them.

## 2. Writing prompts that work: role, context, task, format

A **prompt** is the message you type to the AI. The answer you get depends heavily on how well you ask.

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: ordering momo</p>

Walk into a momo shop and just say "momo", and the didi has to guess. Buff or chicken? Steam or jhol? How many plates? Eating here or parcel? Say "two plates of chicken jhol momo, extra spicy, parcel please" and you get exactly what you wanted. Prompts work the same way.

</div>

A good prompt has four parts:

| Part | Question it answers | Example |
|---|---|---|
| **Role** | Who should the AI act as? | "You are a patient Python tutor for beginners." |
| **Context** | What does it need to know? | "I have a pandas DataFrame called `invoices` with columns ..." |
| **Task** | What exactly should it do? | "Write code to find total amount per payment method." |
| **Format** | How should the answer look? | "Give short code with comments and a one-line explanation." |

**Avoid:** a vague prompt like this one.

```py
analyse my data
```

The AI doesn't know what data you have, which columns, or what you want to find out. It will invent column names and give you a generic answer.

**Better:** a prompt with all four parts.

```py
You are a patient Python tutor for a beginner who knows Excel.
I have a pandas DataFrame called `invoices` with these columns:
invoice_id, date, customer, city, category, payment_method, amount_npr, status.
`amount_npr` is a number in Nepali rupees. `status` is one of Paid, Pending, Late.
Task: write pandas code that shows the total amount_npr for each payment_method,
sorted from biggest to smallest, and only for invoices with status "Paid".
Format: one short code block with a comment on every line, then one sentence
explaining what the result means.
```

<div class="admonition tip" markdown="1">
<p class="admonition-title">Tip: give the AI your real column names</p>

The easiest way to give context is to paste the output of `df.columns` and `df.head(3)`. Only do this when the data has no personal information in it (see section 6).

</div>


```python
# Copy this output into your prompt so the AI knows the real column names
print(list(invoices.columns))
print(invoices.dtypes)
```

    ['invoice_id', 'date', 'customer', 'city', 'category', 'payment_method', 'amount_npr', 'status']
    invoice_id            str
    date                  str
    customer              str
    city                  str
    category              str
    payment_method        str
    amount_npr        float64
    status                str
    dtype: object


## 3. Asking AI to explain code and errors

AI is very good at turning intimidating code into plain English. Paste a line and ask *"Explain this line by line for a beginner."*

```py
invoices.groupby("city")["amount_npr"].agg(["count", "mean"]).round(0)
```

A typical answer: *"Group the rows by city, take the `amount_npr` column, and for each city calculate how many invoices there are and their average amount, rounded to whole rupees."*

It's just as useful for errors. Here's a common one, made on purpose:


```python
try:
    invoices["Amount"].sum()     # wrong column name
except KeyError as error:
    print("KeyError:", error)
```

    KeyError: 'Amount'


<div class="admonition tip" markdown="1">
<p class="admonition-title">A good "explain my error" prompt</p>

"I am a beginner using pandas in Google Colab. I ran `invoices["Amount"].sum()` and got `KeyError: 'Amount'`. My columns are: invoice_id, date, customer, city, category, payment_method, amount_npr, status. Explain in simple words what went wrong and how to fix it."

Include the code, the full error and your column names. In Colab you can also click the "Explain error" button that appears under an error.

</div>

## 4. Generate code, then verify it

If you take one habit from this page, take this one: don't trust AI code just because it runs. Code can run perfectly and still answer the wrong question. It's like counting your change at the kirana pasal before you walk out. The shopkeeper is probably honest, but a quick count catches a mistake before it costs you.

Suppose we used the good prompt from section 2 and the AI gave us this code:


```python
# Code suggested by an AI assistant
paid = invoices[invoices["status"] == "Paid"]
ai_result = paid.groupby("payment_method")["amount_npr"].sum().sort_values(ascending=False)
ai_result
```




    payment_method
    eSewa            790770.0
    Khalti           547260.0
    Bank Transfer    410460.0
    Cash             286610.0
    Name: amount_npr, dtype: float64



It runs, but is it right? Let's check one number a different, slower way: filter by hand for eSewa and Paid, then add up.


```python
# Manual check: Paid + eSewa, calculated a different way
esewa_paid = invoices[(invoices["payment_method"] == "eSewa") & (invoices["status"] == "Paid")]
manual_total = esewa_paid["amount_npr"].sum()

print("AI code says :", ai_result["eSewa"])
print("Manual check :", manual_total)
print("Match?       :", ai_result["eSewa"] == manual_total)
```

    AI code says : 790770.0
    Manual check : 790770.0
    Match?       : True



```python
# A second sanity check: the parts should add up to the whole
print("Sum of AI groups   :", ai_result.sum())
print("Total of all Paid  :", paid["amount_npr"].sum())
```

    Sum of AI groups   : 2035100.0
    Total of all Paid  : 2035100.0


<div class="admonition tip" markdown="1">
<p class="admonition-title">Quick ways to verify AI code</p>

1. Recalculate one number a different way (as above), or in Excel.
2. Check that the parts add up to the total.
3. Look at the size. Does the number of rows make sense? (`len(df)`, `.shape`)
4. Ask yourself whether the answer is plausible. A tuition fee of NPR 50 or an average mobile recharge of NPR 90,000 should make you suspicious.

</div>

### Exercise

An AI says: *"To find the average Hotel Booking amount in Pokhara, use `invoices[invoices["city"] == "Pokhara"]["amount_npr"].mean()`."* Run it, then check whether it really answers the question.


```python
# Write your code below
# Hint: does the AI code filter by category at all?


```

<details markdown="1">
<summary>Show answer</summary>

The AI forgot the **category** filter, so it gives the average of *all* Pokhara invoices. The correct code:

```py
pokhara_hotel = invoices[(invoices["city"] == "Pokhara") & (invoices["category"] == "Hotel Booking")]
print(pokhara_hotel["amount_npr"].mean())
```

</details>

## 5. Hallucinations and confident wrong numbers

A **hallucination** is when an AI makes something up and presents it as fact. In data work you'll mostly meet two kinds.

The first is made-up column names. If you don't tell the AI your columns, it guesses names that sound right.


```python
# AI guessed column names that do not exist in our data
ai_code_columns = ["amount", "payment_type", "customer_name"]

for col in ai_code_columns:
    print(f"{col:15s} exists? {col in invoices.columns}")
```

    amount          exists? False
    payment_type    exists? False
    customer_name   exists? False


The second is confident wrong numbers. Paste a summary and ask "what is the total?", and a chat AI may do the arithmetic in its head and get it wrong. It won't tell you it's unsure.


```python
# Imagine the AI read our data and said: "The average invoice is about NPR 3,500."
ai_claim = 3500
real_mean = invoices["amount_npr"].mean()
print("AI claimed :", ai_claim)
print("Real value :", round(real_mean))
print("Off by     :", round(real_mean - ai_claim), "NPR")
```

    AI claimed : 3500
    Real value : 4414
    Off by     : 914 NPR


<div class="admonition warning" markdown="1">
<p class="admonition-title">Rule of thumb</p>

Let the AI write the code, but let Python do the maths. Every number in your report should come from code you ran, not from the AI's chat reply.

</div>

## 6. Privacy: keep personal data out of public AI tools

<div class="admonition danger" markdown="1">
<p class="admonition-title">Privacy first</p>

When you paste data into a public chatbot, it leaves your computer and goes to a company's servers. It may be stored, and on some free plans it may be used to train future models.

Never paste customer names, phone numbers, citizenship numbers, addresses, loan details, salaries, or health or exam records of real people. In Nepal the **Individual Privacy Act 2075 (2018)** protects personal information, and your employer (a bank, a cooperative, a hospital) will have its own rules too. Treat customer data the way you'd treat someone's ATM PIN.

</div>

The fix is to **anonymise** first: replace personal details with codes, and share only the columns the AI actually needs.


```python
# Our invoices have real-looking names. Let's mask them before sharing anything.
sample = invoices.head(5).copy()
sample[["invoice_id", "customer", "city", "amount_npr"]]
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
      <th>customer</th>
      <th>city</th>
      <th>amount_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1024</td>
      <td>Dipesh Shrestha</td>
      <td>Pokhara</td>
      <td>680.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1358</td>
      <td>Dipesh Joshi</td>
      <td>Kathmandu</td>
      <td>360.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1123</td>
      <td>Bikash Bhandari</td>
      <td>Pokhara</td>
      <td>7000.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1025</td>
      <td>Manisha Limbu</td>
      <td>Lalitpur</td>
      <td>830.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1231</td>
      <td>Sagar Maharjan</td>
      <td>Chitlang</td>
      <td>7930.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Give every customer a code like CUST-001 instead of their name
codes = {name: f"CUST-{i+1:03d}" for i, name in enumerate(invoices["customer"].unique())}

safe = invoices.copy()
safe["customer"] = safe["customer"].map(codes)
safe[["invoice_id", "customer", "city", "amount_npr"]].head()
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
      <th>customer</th>
      <th>city</th>
      <th>amount_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>INV-1024</td>
      <td>CUST-001</td>
      <td>Pokhara</td>
      <td>680.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>INV-1358</td>
      <td>CUST-002</td>
      <td>Kathmandu</td>
      <td>360.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>INV-1123</td>
      <td>CUST-003</td>
      <td>Pokhara</td>
      <td>7000.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>INV-1025</td>
      <td>CUST-004</td>
      <td>Lalitpur</td>
      <td>830.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>INV-1231</td>
      <td>CUST-005</td>
      <td>Chitlang</td>
      <td>7930.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Even safer: share only the structure (column names + types), not the rows at all
print(safe.dtypes)
```

    invoice_id            str
    date                  str
    customer              str
    city                  str
    category              str
    payment_method        str
    amount_npr        float64
    status                str
    dtype: object


<div class="admonition tip" markdown="1">
<p class="admonition-title">What to share, safest first</p>

1. Only the column names and types. For code help this is usually enough.
2. A few rows of made-up data with the same columns.
3. Anonymised rows, with names replaced by codes and ID numbers removed.
4. If you need more than that, use an AI tool your organisation has approved for this kind of data.

</div>

## 7. AI for brainstorming charts and summarising findings

AI isn't only for code. It's also useful to think out loud with. For example, to brainstorm charts:

```py
I have homestay booking data with columns: check_in (date), room_type, guest_origin,
booking_channel, price_per_night_npr, nights, rating. Suggest 5 charts that would help
a homestay owner in Chitlang decide when to raise prices and where to advertise.
For each, say the chart type and the columns to use.
```

Or to summarise your findings. Paste your own results here, not the raw data:

```py
Here are my results: total paid amount by payment method was eSewa NPR X,
Khalti NPR Y, Bank Transfer NPR Z, Cash NPR W. Late payments are highest in Kathmandu.
Write 3 plain-English bullet points for a shop owner who does not know statistics.
```

Then edit what it writes. Check every number against your notebook and add your own judgement.

## 8. Prompt library for each course stage

| Course stage | Prompt you can adapt |
|---|---|
| **Python basics (1.1)** | "Explain what a `for` loop does using an example of counting momo plates. I am a beginner." |
| **Pandas (1.2)** | "My DataFrame `df` has columns [paste]. Write pandas code to show the top 5 customers by total amount, with comments." |
| **Cleaning (1.3)** | "My `amount_npr` column has values like 'Rs. 3,840' and blanks. Write code to turn it into numbers and explain each step." |
| **EDA & charts (Module 2)** | "Suggest 4 charts to explore [columns]. For each, explain what question it answers." |
| **Chart polish** | "Improve this matplotlib code: add a title, axis labels with units (NPR), and make it readable on a projector." |
| **Models (Module 3)** | "Explain what accuracy, precision and recall mean using a cooperative loan example. No formulas first." |
| **Errors (any time)** | "I ran [code] and got [full error]. My columns are [list]. Explain in simple words and fix it." |
| **Report writing** | "Here are my findings [paste results]. Turn them into 3 bullet points for a non-technical manager. Do not add new numbers." |

## Class activity: Catch the AI's mistake

<div class="admonition activity" markdown="1">
<p class="admonition-title">In class (15 minutes, pairs)</p>

I'll put the four "AI answers" below on the projector. Each has exactly one mistake. In pairs, find it; you can run code to check. The first pair to explain both the mistake and the fix in one sentence gets a cup of chiya (or at least a round of applause).

The four answers:

- **A:** "Use `invoices['amount'].sum()` to get the total."
- **B:** "To find late Khalti payments, use: `invoices[(invoices['status'] == 'Late') | (invoices['payment_method'] == 'Khalti')]`"
- **C:** "The most common payment method in your data is Cash."
- **D:** "Sure, paste your cooperative's member list with names and phone numbers and I'll find who pays late."

</div>

<details markdown="1">
<summary>Show answers</summary>

- **A:** the column is called `amount_npr`, not `amount` (a hallucinated column name).
- **B:** `|` means OR. It should be `&` (AND), otherwise you get *all* late payments *plus all* Khalti payments.
- **C:** a confident wrong fact. Check with `invoices["payment_method"].value_counts()`: eSewa is the most common.
- **D:** a privacy problem. Never paste names and phone numbers; anonymise first or share only column names.

</details>


```python
# Check answer C yourself
invoices["payment_method"].value_counts()
```




    payment_method
    eSewa            232
    Khalti           150
    Bank Transfer    133
    Cash              85
    Name: count, dtype: int64



## Academic integrity: using AI honestly

<div class="admonition note" markdown="1">
<p class="admonition-title">How to use AI in this course</p>

Say when you've used it. A short note at the end of your notebook is enough, for example: *"I used ChatGPT to suggest the groupby code in Section 3 and to explain a KeyError. I verified the results manually."*

You're responsible for every line and every number you submit, whoever wrote it. "The AI said so" isn't an excuse, and if you can't explain a line of code in your own words, you aren't ready to submit it.

Some tasks, such as an exam or a lab on unseen data, may not allow AI at all, so check the policy for each one.

</div>

## Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">Watch out for</p>

- Vague prompts ("analyse my data"), which get vague, generic answers.
- Copying, pasting and submitting without running or checking the code.
- Taking numbers from the chat instead of from your own code output.
- Pasting real personal data into a public chatbot.
- Not telling the AI the real column names, then wondering why the code gives a `KeyError`.

</div>

## Check your understanding

**1.** What are the four parts of a good prompt?

<details markdown="1">
<summary>Show answer</summary>

**Role** (who the AI should be), **context** (what it needs to know, such as column names), **task** (exactly what to do) and **format** (how the answer should look).

</details>

**2.** The AI's code runs without errors. Does that mean the answer is correct?

<details markdown="1">
<summary>Show answer</summary>

No. Code can run and still answer the wrong question (for example, a missing filter). Verify one number a different way and check that parts add up to the total.

</details>

**3.** Your manager asks you to use ChatGPT to find patterns in the cooperative's loan file, which has member names and phone numbers. What do you do?

<details markdown="1">
<summary>Show answer</summary>

Don't paste the file. Remove or mask names and phone numbers first, or share only the column names and ask the AI to write code that you run yourself. Better still, use an AI tool your organisation has approved.

</details>

**4.** What is a "hallucination"?

<details markdown="1">
<summary>Show answer</summary>

When an AI confidently invents something that is not true, such as a column that does not exist or a wrong total.

</details>

## Using this in your project

- [ ] Use AI to brainstorm questions and chart ideas for your dataset, then keep the ones that matter to your audience.
- [ ] Give the AI your real column names (no personal data) when asking for code.
- [ ] For every important number in your report, add one verification cell, either a manual check or a "parts add up to the whole" check.
- [ ] Anonymise any personal data before it goes near an AI tool.
- [ ] End your notebook with a short AI use statement: which tool, what for, and how you checked it.

## Further reading

- [Google Colab: using the AI features](https://colab.research.google.com/) (look for the Gemini button in any code cell).
- [Prompt engineering overview (Anthropic docs)](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview): clear, beginner-friendly tips that work for any AI.
- [OpenAI: prompt engineering best practices](https://help.openai.com/en/articles/6654000-best-practices-for-prompt-engineering-with-the-openai-api).

## Vocabulary

| Word | Plain meaning |
|---|---|
| AI assistant | A chatbot (ChatGPT, Claude, Gemini, Copilot) that answers questions and writes code |
| Prompt | The message or question you type to the AI |
| Hallucination | When the AI confidently makes something up |
| Verify | Check a result a second, independent way |
| Anonymise | Remove or mask details that identify a real person |
| Personal data | Any information about an identifiable person: name, phone, ID number, address |
| Disclose | Openly say that you used AI and how |
