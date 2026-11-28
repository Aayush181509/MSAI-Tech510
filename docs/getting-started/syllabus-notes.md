# Syllabus Notes & Corrections

The printed syllabus is the official document. This page lists the places where it has a **mistake**, an **inconsistency** or a **gap**, and explains how this course site handles each one.

<div class="admonition fix" markdown="1">
<p class="admonition-title">🛠️ Most important: "KNN segmentation" should be K-Means</p>

The Module 3 Session 2 assignment ("Project: Modelling") and its rubric ask you to *"perform a K-Nearest Neighbors (KNN) segmentation and justify your choice of k"*.

- **KNN (K-Nearest Neighbours)** is a **supervised classifier**. It needs labels (known answers) and predicts the label of a new row from its *k* nearest neighbours.
- **Segmentation** means finding groups **without labels**. That is **unsupervised clustering**, done with **K-Means**.

Both have a "k", but it means different things:

| | KNN | K-Means |
|---|---|---|
| Type | Supervised (classification) | Unsupervised (clustering) |
| Needs labels? | Yes | No |
| What *k* means | How many neighbours vote | How many groups to create |
| How to choose *k* | Try several values, compare accuracy on test data | Elbow method + silhouette score |
| Example | "Will this cooperative member repay late?" | "What types of supermarket customers do we have?" |

**What to do for the assignment:** perform **K-Means segmentation** and justify *k* with the elbow method and silhouette score. If you also use KNN, use it as a **classifier** and justify its *k* with an accuracy-vs-k plot. See [Session 3.2](../Tech510/12_supervised_unsupervised.md).

</div>

## Topics promised but not taught in a session

These appear in the course description or the CLOs but have no session of their own. A **bonus page** covers each one:

| Promised in | Topic | Bonus page |
|---|---|---|
| CLO 3 | SQL | [SQL Basics with Python](../Tech510/b3_sql_basics.md) |
| CLO 6 | Interactive dashboards with Plotly/Streamlit, and Power BI | [Interactive Dashboards](../Tech510/b5_interactive_dashboards.md) |
| CLO 1 | Data lifecycle & cloud computing | [Data Lifecycle & Cloud](../Tech510/b6_data_lifecycle_cloud.md) |
| Description | Data scraping | [Web Scraping & APIs](../Tech510/b4_web_scraping.md) |
| Description | Statistical analysis | [Statistics in Plain English](../Tech510/b2_statistics.md) |
| Module 1 title | "Emerging AI Tools" / AI-assisted tools | [AI Assistants for Data Analysis](../Tech510/b1_ai_tools.md) |

## Inconsistent CLO numbers

The session descriptions and the alignment matrix give different CLOs for the same task. This site follows the **alignment matrix**, which matches the CLO wording:

| Task | Session text says | Alignment matrix says |
|---|---|---|
| Labs 1.2, 1.3 and "Analyzing the Data" (Python/Pandas) | CLO 2 | **CLO 3** |
| Project Work: EDA / Data Visualization | CLO 2 | **CLO 4** |
| Mid-project presentation | CLO 5 | **CLO 4, 5** |
| Creating a project chart | CLO 5 | **CLO 4** |
| Project: Modelling | CLO 4 | **CLO 5** |
| Reflection | CLO 5 | **CLO 1** |

## Grading notes

- The note at the end of the syllabus says the project is worth **40%**. The project items in the grading table add up to **55%**: concept note 10 + EDA 10 + presentation 10 + modelling 5 + final 20. **Ask your instructor which figure is correct.** The table totals 100% with professionalism included.
- **Session 1.5 "Analyzing the Data"** has no weight or deadline listed. Treat it as a required step of the team project.
- **Session 2.2 "Project Work: Data Visualization"** has no weight listed either.

## Small copy-paste issues

- **Lab 1.2** asks for a *"summary of the final cleaned dataset"*, but cleaning is taught in 1.3. For 1.2, summarise the dataset **as loaded**.
- **The Lab 1.2 rubric** includes "Team accountability", but the lab is individual. Focus on your own notebook quality.
- **The pre-processing rubric** has two criteria numbered "8". They are Notebook quality (5%) and Accountability (5%).
- Some rubric cells contain stray numbers ("1", "2"). Ignore them.
- **Reading load:** some sessions list very large page ranges (e.g. *Data Preparation for ML* pp. 37–313 for one session). Treat those as **reference**. Each session page lists the core reading.
