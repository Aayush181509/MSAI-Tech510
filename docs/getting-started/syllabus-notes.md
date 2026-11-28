# Syllabus Notes & Corrections

The printed syllabus is the official document. While preparing these notes I found a few errors, inconsistencies and gaps in it. They're listed here, along with how the course site deals with each one.

<div class="admonition fix" markdown="1">
<p class="admonition-title">The main one: "KNN segmentation" should be K-Means</p>

The Module 3 Session 2 assignment ("Project: Modelling") and its rubric ask you to *"perform a K-Nearest Neighbors (KNN) segmentation and justify your choice of k"*.

KNN (K-Nearest Neighbours) is a supervised classifier. It needs labelled examples and predicts the label of a new row by looking at its *k* most similar rows. Segmentation is different: you're looking for groups in data that has no labels, which is clustering, and the method taught in Session 3.2 for that is K-Means. Both methods have a "k", but it means something different in each:

| | KNN | K-Means |
|---|---|---|
| Type | Supervised (classification) | Unsupervised (clustering) |
| Needs labels? | Yes | No |
| What *k* means | How many neighbours vote | How many groups to create |
| How to choose *k* | Try several values, compare accuracy on test data | Elbow method + silhouette score |
| Example | "Will this cooperative member repay late?" | "What types of supermarket customers do we have?" |

For the assignment, do the segmentation with K-Means and justify *k* with the elbow method and silhouette score. If you also use KNN, use it as a classifier and justify its *k* with an accuracy-vs-k plot. See [Session 3.2](../Tech510/12_supervised_unsupervised.md).

</div>

## Topics promised but not taught in a session

These appear in the course description or the CLOs but have no session of their own. Each one has an extra page on this site:

| Promised in | Topic | Bonus page |
|---|---|---|
| CLO 3 | SQL | [SQL Basics with Python](../Tech510/b3_sql_basics.md) |
| CLO 6 | Interactive dashboards with Plotly/Streamlit, and Power BI | [Interactive Dashboards](../Tech510/b5_interactive_dashboards.md) |
| CLO 1 | Data lifecycle & cloud computing | [Data Lifecycle & Cloud](../Tech510/b6_data_lifecycle_cloud.md) |
| Description | Data scraping | [Web Scraping & APIs](../Tech510/b4_web_scraping.md) |
| Description | Statistical analysis | [Statistics in Plain English](../Tech510/b2_statistics.md) |
| Module 1 title | "Emerging AI Tools" / AI-assisted tools | [AI Assistants for Data Analysis](../Tech510/b1_ai_tools.md) |

## Inconsistent CLO numbers

The session descriptions and the alignment matrix give different CLOs for the same task. These notes follow the alignment matrix, because it matches the wording of the CLOs:

| Task | Session text says | Alignment matrix says |
|---|---|---|
| Labs 1.2, 1.3 and "Analyzing the Data" (Python/Pandas) | CLO 2 | CLO 3 |
| Project Work: EDA / Data Visualization | CLO 2 | CLO 4 |
| Mid-project presentation | CLO 5 | CLO 4, 5 |
| Creating a project chart | CLO 5 | CLO 4 |
| Project: Modelling | CLO 4 | CLO 5 |
| Reflection | CLO 5 | CLO 1 |

## Grading notes

The note at the end of the syllabus says the project is worth 40% of the grade, but the project items in the grading table add up to 55% (concept note 10, EDA 10, presentation 10, modelling 5, final 20). The table itself totals 100% once professionalism is included, so it is probably the 40% figure that's out of date. This will be confirmed in class.

Two project steps have no weight listed at all: "Analyzing the Data" in Session 1.5 and "Project Work: Data Visualization" in Session 2.2. Treat both as required stages of the team project, since later deliverables build on them.

## Smaller copy-paste issues

- Lab 1.2 asks for a "summary of the final cleaned dataset", but cleaning isn't taught until 1.3. For 1.2, summarise the dataset as loaded.
- The Lab 1.2 rubric has a team accountability row even though the lab is individual. You can ignore it.
- The pre-processing rubric numbers two criteria as "8". They are notebook quality (5%) and accountability (5%).
- A few rubric cells contain stray numbers such as "1" or "2". These are leftovers and mean nothing.
- Some sessions list very long reading ranges, for example pp. 37–313 of *Data Preparation for Machine Learning* for a single session. Treat those as reference material. Each session page lists the reading that actually matters for that week.
