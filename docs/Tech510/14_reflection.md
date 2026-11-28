# Session 3.4 — Reflection, Peer Feedback & Portfolio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/14_reflection.ipynb)

**Big idea:** Learning sticks when you stop and look back. Today you map how far you have come, give and receive useful feedback, and package your work into a portfolio that shows employers what you can do.

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this session you can:

- **Reflect** on your personal learning growth across the data-analytics workflow.
- **Give and use** constructive peer feedback.
- **Finalise a portfolio** of notebooks, visuals and your capstone deliverable.

</div>

🧭 **Where we are:** This is the final session. In Session 3.3 you presented your capstone. Today we look back over the whole course and plan what comes next.

## ▶️ Setup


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
print("Ready for the last session! 🎓")
```

    Ready for the last session! 🎓


## 1. The journey map: look how far you have come

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the trek to Chitlang</p>

When you walk the old trail from Kathmandu over the hill to Chitlang, you keep your eyes on the next step. Only at the top of the pass, when you turn around, do you see the whole valley behind you and realise how far you climbed. Today is that moment at the top of the pass.

</div>


```python
# The course as a journey: each stop is one thing you learned
stops = [
    ("Python basics", 1), ("NumPy & Pandas", 1), ("Cleaning data", 1),
    ("EDA", 2), ("Matplotlib", 2), ("Seaborn", 2), ("Dashboards\n& stories", 2),
    ("ML foundations", 3), ("KNN, regression\n& K-Means", 3),
    ("Capstone", 3), ("Reflection", 3),
]
colours = {1: "#81b29a", 2: "#f2cc8f", 3: "#e07a5f"}

fig, ax = plt.subplots(figsize=(12, 3.2))
x = np.arange(len(stops))
ax.plot(x, np.zeros(len(stops)), color="grey", zorder=1)
for i, (name, module) in enumerate(stops):
    ax.scatter(i, 0, s=300, color=colours[module], zorder=2, edgecolor="black")
    ax.text(i, 0.12 if i % 2 == 0 else -0.12, name, ha="center",
            va="bottom" if i % 2 == 0 else "top", fontsize=9)
for m, label in [(1, "Module 1: Data basics"), (2, "Module 2: Seeing data"), (3, "Module 3: Learning from data")]:
    ax.scatter([], [], s=120, color=colours[m], edgecolor="black", label=label)
ax.set_ylim(-0.35, 0.35)
ax.set_xlim(-0.8, len(stops) - 0.2)
ax.axis("off")
ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.25), frameon=False)
ax.set_title("Your TECH 510 journey: from your first line of Python to a full analytics project")
plt.show()
```


    
![png](14_reflection_files/14_reflection_4_0.png)
    


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Think before you scroll</p>

Look at the map. Which stop felt **hardest** when you were there? Which one feels **easy** now? Write both down; they are the start of your reflection.

</div>

| Module | You can now... | Proof in your portfolio |
|---|---|---|
| **1. Data basics** | Load, inspect, filter, clean and summarise data with Pandas | Lab: data loading & cleaning notebook |
| **2. Seeing data** | Explore data, build clear charts and tell a story with them | EDA notebook, dashboard or chart story |
| **3. Learning from data** | Train, evaluate and responsibly interpret ML models; deliver a capstone | Modelling notebook, final report, slides |

## 2. Self-assessment: your skills radar

A **radar chart** (also called a spider chart) shows several scores around a circle. A bigger, rounder shape means stronger, more balanced skills.

**Edit the numbers below** (1 = "I'm lost", 3 = "I can do it with notes", 5 = "I could teach it"), then re-run the cells. Be honest: nobody grades this chart.


```python
# ✍️ EDIT YOUR OWN SCORES (1 to 5), then press Shift + Enter
my_scores = {
    "Python basics": 3,
    "Loading & cleaning": 3,
    "Exploring (EDA)": 3,
    "Charts & storytelling": 3,
    "Machine learning": 2,
    "Model evaluation": 2,
    "Ethics & responsibility": 3,
    "Presenting & teamwork": 3,
}
```


```python
# Optional: your scores from the START of the course, to see your growth
start_scores = {skill: 1 for skill in my_scores}    # change these if you remember differently
```


```python
labels = list(my_scores.keys())
now = list(my_scores.values())
before = [start_scores[s] for s in labels]

angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
# Close the shape by repeating the first point at the end
angles_c, now_c, before_c = angles + angles[:1], now + now[:1], before + before[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
ax.plot(angles_c, before_c, color="grey", linestyle="--", label="Start of course")
ax.fill(angles_c, now_c, color="#e07a5f", alpha=0.3)
ax.plot(angles_c, now_c, color="#e07a5f", linewidth=2, label="Now")
ax.set_xticks(angles)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 5)
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_title("My TECH 510 skills radar (1 = lost, 5 = could teach it)", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.show()
```


    
![png](14_reflection_files/14_reflection_9_0.png)
    



```python
# Your strongest and weakest skills, found automatically
scores = pd.Series(my_scores).sort_values()
print("💪 Strongest:", scores.index[-1], "(", scores.iloc[-1], ")")
print("🌱 Grow next:", scores.index[0], "(", scores.iloc[0], ")")
print("Average score:", round(scores.mean(), 1), "out of 5")
```

    💪 Strongest: Presenting & teamwork ( 3 )
    🌱 Grow next: Machine learning ( 2 )
    Average score: 2.8 out of 5


### ✍️ Your turn

Pair up. Show your partner your radar. Each of you says **one** skill you think the other has under-rated, with evidence ("*You explained the confusion matrix to me, so that's at least a 4!*").

## 3. How to write a reflection

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the end-of-season talk at the momo shop</p>

After a busy Dashain season, a good momo shop owner sits down with the staff over chiya: *What happened? Why did we run out of dough on Navami? What will we do differently at Tihar?* That chat is a reflection. It is not a diary of events; it is **learning from** the events.

</div>

### Framework 1: What? → So what? → Now what?

| Step | Question | Example sentence starter |
|---|---|---|
| **What?** | What happened? What did I do? | "In the modelling assignment I tried KNN without scaling, and my accuracy was worse than guessing." |
| **So what?** | Why does it matter? What did I learn? | "This taught me that models only see numbers, so big numbers can drown out important clues." |
| **Now what?** | What will I do differently? | "Now I check the range of every column first, and I scale before any distance-based model." |

### Framework 2: the Gibbs cycle (simplified)

The **Gibbs reflective cycle** is a six-step loop. Think of it as a longer version of the ladder above.

1. **Description:** What happened?
2. **Feelings:** What was I thinking and feeling? (Confused? Proud? Panicked at an error message?)
3. **Evaluation:** What went well, and what went badly?
4. **Analysis:** *Why* did it go that way?
5. **Conclusion:** What did I learn?
6. **Action plan:** What will I do next time?

### Weak vs strong reflection

<div class="admonition warning" markdown="1">
<p class="admonition-title">❌ A weak reflection</p>

"This course was very good and I learned a lot about Python and machine learning. At first it was hard but then it became easy. The teacher was helpful. I will use this in the future."

*Why it is weak:* no specific example, no feelings or reasons, no evidence of learning, and no concrete next step. It could have been written by anyone, about any course.

</div>

<div class="admonition tip" markdown="1">
<p class="admonition-title">✅ A strong reflection</p>

"In week 2, I spent an hour stuck on a `KeyError` because I typed `Amount` instead of `amount_npr`. I felt frustrated and almost gave up on coding. When my partner showed me how to read the **last line** of an error message, I realised errors are clues, not failures. By the capstone, I fixed most errors in a few minutes using `df.columns` and Google. My biggest growth was in **cleaning data**: our homestay dataset hid 144 'None' activities as missing values, and I caught it. My weakest area is still **model evaluation**: I understand accuracy, but I am not yet confident choosing between precision and recall. In the next three months I will complete the Kaggle 'Intro to Machine Learning' course and redo my capstone model with cross-validation."

*Why it is strong:* specific moments, honest feelings, evidence of growth, a clear weakness, and a measurable next step.

</div>

### ✍️ Your turn

Write three sentences, one for each step of **What? → So what? → Now what?**, about **one** moment in this course.


```python
# ✍️ Write your reflection as comments (or in a Markdown cell)
# What?
# So what?
# Now what?
```

## 4. Giving and receiving peer feedback

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: tasting your friend's achar</p>

Your friend asks you to taste her tomato achar. "It's bad" helps nobody. "It's nice" helps nobody either. "When I tasted it with the momo (*situation*), the timur was very strong (*behaviour*), so I couldn't taste the tomato (*impact*)" — now she knows exactly what to change.

</div>

### The SBI method: Situation → Behaviour → Impact

| Part | Meaning | Example |
|---|---|---|
| **Situation** | When and where | "In your presentation's findings section..." |
| **Behaviour** | What you observed (facts, not judgments about the person) | "...the bar chart had no axis labels and the title said 'Chart 1'..." |
| **Impact** | The effect it had on you or the audience | "...so I didn't know whether the bars were rupees or bookings, and I missed your main point." |

Add a **suggestion** at the end if you can: "*A finding title like 'Facebook brings 36% of bookings' would make it instant.*"

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Golden rules of feedback</p>

- Be **specific** and **kind**: talk about the work, never the person.
- Use **"I"** statements: "I found it hard to follow..." not "You confused everyone."
- Balance: at least one **strength** for every **improvement**.
- **Receiving** feedback: say "thank you", ask one clarifying question, and don't argue on the spot. Decide later what to use.

</div>

### Peer-feedback form (template)

Copy this form for the team you review.

```py
PEER FEEDBACK FORM — TECH 510 Capstone
Reviewer name: ____________   Team reviewed: ____________   Date: ________

Rate each area 1–5 and give one SBI comment.
| Area                         | Score (1–5) | SBI comment (Situation, Behaviour, Impact) |
|------------------------------|-------------|--------------------------------------------|
| Clear question & context     |             |                                            |
| Data preparation explained   |             |                                            |
| Visuals tell the story       |             |                                            |
| Model & evaluation           |             |                                            |
| Recommendations actionable   |             |                                            |
| Ethics & limitations         |             |                                            |
| Delivery & teamwork          |             |                                            |

🟢 One thing this team did really well: ______________________________
🟡 One thing that would make it even better: _________________________
❓ One question I still have: _________________________________________
```

### ✍️ Your turn

Rewrite this weak feedback using SBI: "*Your slides were too busy.*"

<details markdown="1">
<summary>👀 Show an example</summary>

"On your model results slide (**S**), there were four charts and a full paragraph of text (**B**), so I couldn't decide where to look and missed your accuracy number (**I**). Maybe show one chart with the key number in large font?"

</details>

## 5. Building your portfolio

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: the shop front</p>

A kirana pasal can have excellent goods inside, but if the shutter is half closed and nothing is on display, customers walk past. Your skills are the goods; your **portfolio** is the shop front.

</div>

### Step-by-step

1. **Create a GitHub account** (free) at github.com. Use a professional username, such as `sita-shrestha-data`.
2. **Make one repository** called something like `tech510-portfolio`.
3. **Upload 3–4 of your best notebooks**: one cleaning, one visualisation, one model, plus the capstone. In Colab: *File → Save a copy in GitHub*.
4. **Clean each notebook** before uploading:
    - Restart and run all, so there are no errors and the outputs are visible.
    - A title and a two-line summary at the top.
    - Markdown headings and a "What this tells us" line after key outputs.
    - Remove personal or sensitive data.
5. **Write a README**: the front page of your repository.
6. **Share it on LinkedIn** with a short post.

### README template

```py
# Sita Shrestha — Data Analytics Portfolio

MSAI student in Nepal. I turn messy business data into clear decisions.

## Projects
| Project | What I did | Skills |
|---|---|---|
| Chitlang Homestay Revenue (capstone) | Cleaned 700 bookings, found revenue levers, built a regression model | Pandas, Matplotlib, scikit-learn |
| Sahakari Late-Payment Model | KNN & logistic regression with fairness checks | Classification, ethics |
| Supermarket Segments | K-Means segmentation with elbow + silhouette | Clustering, business actions |

## Contact
LinkedIn: ... | Email: ...
```

### LinkedIn post tips

- **Start with the result**, not the course: "*I found that longer stays are the biggest revenue lever for Chitlang homestays. Here's how. 👇*"
- Add **one strong chart** image.
- Three or four short lines on what you did and learned, plus a link to the GitHub repo.
- Thank your team and tag them (with their permission).
- Use 2–3 hashtags such as `#DataAnalytics #Nepal #MachineLearning`.
- **Never post private or sensitive data**, even if it is anonymised.

## 6. What next? A learning roadmap

| Next skill | Why it matters | Free resources |
|---|---|---|
| **SQL** | Most company data lives in databases; SQL is asked in almost every analyst interview | [SQLBolt](https://sqlbolt.com/), [Kaggle: Intro to SQL](https://www.kaggle.com/learn/intro-to-sql) |
| **Power BI / Tableau** | Banks, NGOs and telecoms in Nepal use dashboards every day | [Microsoft Learn: Power BI](https://learn.microsoft.com/en-us/training/powerplatform/power-bi), Tableau Public |
| **Statistics** | To know when a pattern is real or just luck | [Khan Academy: Statistics](https://www.khanacademy.org/math/statistics-probability), StatQuest videos |
| **More machine learning** | Better models, cross-validation, feature engineering | [Kaggle Learn: Intro & Intermediate ML](https://www.kaggle.com/learn) |
| **Deep learning** | Images, text and speech (e.g. crop-disease photos, Nepali text) | [fast.ai: Practical Deep Learning](https://course.fast.ai/) |
| **Practice on real data** | Build confidence and your portfolio | [Kaggle datasets](https://www.kaggle.com/datasets), Nepal Open Data portals |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 The 30-minute rule</p>

Thirty minutes a day, five days a week, is about **130 hours** in a year: more than this whole course. Small, steady steps beat a once-a-month marathon, just like saving a little in your sahakari every month.

</div>

## 🎲 Class activity: "Tea-stall feedback circle"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (30 minutes)</p>

1. **Pair teams (5 min):** Each team is matched with another team, whose capstone they will review.
2. **Silent review (10 min):** Each person fills in the **peer-feedback form** above for the other team, using SBI comments.
3. **Feedback circle (10 min):** Sit in a circle like a chiya-stall chat. Each reviewer shares **one strength** and **one improvement**. The receiving team may only say "thank you" or ask a clarifying question: no defending!
4. **Commit (5 min):** Each team writes on a card the **one change** they will make before submitting the final portfolio, and pins it on the board.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **A reflection that only describes** what happened, with no "so what" or "now what".
- **Feedback about the person** ("you are lazy") instead of the work.
- **Only praise or only criticism.** Balance both.
- **A portfolio with broken notebooks** (errors, no outputs) or **private data** inside.
- **Vague next steps** ("learn more AI"). Make them specific and time-bound.

</div>

## ✅ Grand quiz: the whole course in 10 questions

**1.** Which Pandas command shows column types and missing values?

<details markdown="1">
<summary>👀 Answer</summary>

`df.info()`.

</details>

**2.** You have a column with `"KTM"`, `"kathmandu"` and `" Kathmandu "`. What is the problem, and what is the fix?

<details markdown="1">
<summary>👀 Answer</summary>

Inconsistent text values for the same city. Clean them with `.str.strip()`, `.str.title()` and replace abbreviations such as `"KTM"` → `"Kathmandu"`.

</details>

**3.** Which chart is best for showing how momo sales change over 12 months?

<details markdown="1">
<summary>👀 Answer</summary>

A **line chart**: it shows change over time.

</details>

**4.** What does `groupby` do in one phrase?

<details markdown="1">
<summary>👀 Answer</summary>

Split into groups → apply a calculation → combine the results.

</details>

**5.** Predicting tomorrow's number of plates sold: classification or regression?

<details markdown="1">
<summary>👀 Answer</summary>

**Regression**: the answer is a number.

</details>

**6.** Why do we keep a hidden test set?

<details markdown="1">
<summary>👀 Answer</summary>

To get an honest score on unseen data, like a real exam. Testing on the training data rewards memorising (overfitting).

</details>

**7.** In KNN, what does k mean? In K-Means?

<details markdown="1">
<summary>👀 Answer</summary>

KNN: how many neighbours **vote**. K-Means: how many **groups** to make.

</details>

**8.** Which method is right for customer segmentation without labels: KNN or K-Means? How do you justify k?

<details markdown="1">
<summary>👀 Answer</summary>

**K-Means**. Justify k with the **elbow plot**, the **silhouette score** and **business sense**.

</details>

**9.** A model is 80% accurate, but always saying "No" would be 85% accurate. Is it a good model?

<details markdown="1">
<summary>👀 Answer</summary>

No. It does worse than the **baseline**. Always compare with the lazy guess.

</details>

**10.** Name two things on the responsible-analysis checklist.

<details markdown="1">
<summary>👀 Answer</summary>

Any two of: bias, privacy, fairness, data quality, honesty about limitations, a human in the loop.

</details>

## 📝 Assignment connection: Discussion Question "Reflection" (3%)

You submit **two things**:

1. A **one-page reflection** (about 400–500 words) covering:
    - **Skills gained**: name specific skills with an example of each (your radar chart can help).
    - **Challenges**: one or two real difficulties and **how you overcame them**.
    - **Next steps**: a specific, time-bound learning plan (use the roadmap).
2. A completed **structured peer-feedback form** for another team, using SBI comments.

**Checklist mapped to the rubric:**

- [ ] **Engagement (25%)**: both parts submitted on time; you took part in the feedback circle.
- [ ] **Quality (25%)**: specific examples, uses a framework (What? So what? Now what? or Gibbs), honest about weaknesses.
- [ ] **Peer interaction (25%)**: feedback form completed with balanced, specific SBI comments; you respond thoughtfully to feedback on your own team's work.
- [ ] **Professionalism (25%)**: clear, respectful writing; proofread; no copied or AI-written reflection.

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Integrity</p>

A reflection is about **your** experience, so an AI chatbot cannot write it for you. Graders can easily spot generic reflections. Use your own moments, mistakes and wins.

</div>

## 📚 Go further

- [University of Edinburgh: the Gibbs reflective cycle](https://www.ed.ac.uk/reflection/reflectors-toolkit/reflecting-on-experience/gibbs-reflective-cycle): a clear guide with examples.
- [Center for Creative Leadership: the SBI feedback model](https://www.ccl.org/articles/leading-effectively-articles/closing-the-gap-between-intent-vs-impact-sbi-inquiry/).
- [GitHub Docs: Quickstart](https://docs.github.com/en/get-started/start-your-journey/hello-world): create your first repository.

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Reflection | Thinking about an experience in order to learn from it |
| What? So what? Now what? | A three-step reflection ladder: fact → meaning → action |
| Gibbs cycle | A six-step reflection loop: describe, feel, evaluate, analyse, conclude, plan |
| SBI | Situation, Behaviour, Impact: a method for specific feedback |
| Peer feedback | Comments from classmates to help improve work |
| Portfolio | A collection of your best work to show others |
| Repository (repo) | A project folder on GitHub |
| README | The front-page description of a repository |
| Radar chart | A circular chart that shows several scores at once |
