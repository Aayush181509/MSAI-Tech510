# Glossary

Plain-English meanings for every technical word in the course, A to Z. When a session page uses a new word, it is listed here too.

| Word | Plain meaning | Everyday example |
|---|---|---|
| **Accuracy** | The share of predictions that were correct | The model got 85 of 100 loan predictions right = 85% |
| **Aggregation** | Combining many rows into one number (sum, mean, count) | Total sales for the month |
| **AI (Artificial Intelligence)** | Computers doing tasks that normally need human intelligence | eSewa's fraud alert, Google Maps traffic |
| **API** | A "menu" a website offers so programs can ask it for data | The weather app asking a weather server for Chitlang's forecast |
| **Array (NumPy)** | A fast "egg tray" of same-type values | `[850, 1200, 640]` electricity bills |
| **Bar chart** | Bars to **compare** categories | Bookings per channel |
| **Bias (data/model)** | A systematic unfairness or error in data or results | A loan model that always rejects farmers |
| **Boxplot** | A chart showing the median, the spread and the outliers | Price per night by room type |
| **Classification** | Predicting a **category** ("will it happen?") | Will this member repay late: yes/no? |
| **Cleaning (data)** | Fixing errors, blanks, duplicates and formats | Turning "Rs. 1,200" into 1200 |
| **Cloud computing** | Renting computers/storage over the internet instead of owning them | Google Drive, Colab |
| **Clustering** | Finding natural groups **without labels** | Customer segments at a supermarket |
| **Column** | One kind of information in a table | `amount_npr` |
| **Confusion matrix** | A table of right and wrong predictions by type | How many "late" members were missed |
| **Correlation** | How strongly two numbers move together (−1 to +1) | Colder days → more jhol momo sold |
| **CRISP-DM** | The 6-step standard process for analytics projects | Business → Data → Prep → Model → Evaluate → Deploy |
| **CSV** | A simple text file of a table, with values separated by commas | `wallet_invoices.csv` |
| **Dashboard** | Several charts and key numbers on one screen | A manager's monthly sales view |
| **Data Analytics** | Examining data to answer questions and support decisions | Which month brings the most homestay guests? |
| **Data Science** | Analytics + statistics + programming + ML to extract knowledge | Building a demand forecasting system |
| **DataFrame** | A table in Pandas (rows × columns), like an Excel sheet | The invoice table |
| **Derived feature** | A new column calculated from existing ones | `price_per_guest = total / guests` |
| **Distribution** | How values are spread out | Most bills are small, a few are huge |
| **Duplicate** | A row that appears more than once | The same invoice recorded twice |
| **EDA** | Exploratory Data Analysis: getting to know data before modelling | The doctor's check-up for data |
| **Elbow method** | A chart to choose the number of clusters in K-Means | Where the curve bends like an elbow |
| **Feature** | An input column used to make a prediction (a "clue") | Income, age, loan amount |
| **Feature engineering** | Creating better features from raw data | Extracting the season from a date |
| **Filter** | Keeping only the rows that match a condition | Only "Late" invoices |
| **groupby** | Split into groups → calculate → combine | Total amount per city |
| **Histogram** | Bars showing how often values fall into ranges | How many bills are in each price range |
| **Imputation** | Filling in missing values with a sensible guess | Fill a blank amount with the median |
| **Index** | The row labels of a table | 0, 1, 2, … on the left |
| **IQR** | Interquartile range: the middle 50% of the data | Used to spot outliers |
| **K-Means** | A clustering algorithm that makes *k* groups | 4 customer segments |
| **KNN** | K-Nearest Neighbours: classify a new row by its *k* most similar rows | "You are like your 5 nearest neighbours" |
| **Label** | The answer column a model learns to predict | `repaid_late` |
| **Library** | A ready-made toolbox of code | Pandas, NumPy, Matplotlib |
| **Line chart** | A line showing a **trend over time** | Daily momo sales across the year |
| **Machine Learning (ML)** | Computers learning patterns from data instead of fixed rules | Spam filters, loan risk models |
| **MAE** | Mean Absolute Error: the average size of a regression mistake | "On average we're off by 12 plates" |
| **Mean** | The average: sum ÷ count | The average bill |
| **Median** | The middle value when sorted; not fooled by extremes | The median salary |
| **Merge / Join** | Combining two tables using a shared column | Adding a province to each city |
| **Missing value (NaN)** | A blank cell | A guest who didn't give a rating |
| **Model** | A learned rule that turns features into predictions | A loan-risk model |
| **Normalisation / Scaling** | Putting numbers on a similar scale | Income (NPR 50,000) vs age (35) |
| **Outlier** | A value far from the others | A NPR 5,00,000 bill among NPR 2,000 bills |
| **Overfitting** | Memorising the training data instead of learning the pattern | Memorising old exam answers |
| **Pandas** | The Python library for tables | `pd.read_csv(...)` |
| **Pipeline** | A fixed sequence of steps applied to data | Load → clean → features → model |
| **Precision** | Of the cases predicted "yes", how many really were yes | Of the flagged loans, how many were truly late |
| **Python** | The programming language we use | — |
| **R² (R-squared)** | How much of the variation a regression model explains (0–1) | 0.8 = it explains 80% |
| **Recall** | Of the real "yes" cases, how many the model caught | Of the truly late payers, how many were flagged |
| **Regression** | Predicting a **number** ("how much?") | How many plates will we sell tomorrow? |
| **Row** | One record in a table | One invoice |
| **Scatter plot** | Dots showing the **relationship** between two numbers | Temperature vs plates sold |
| **Seaborn** | A Python library for attractive statistical charts | `sns.boxplot(...)` |
| **Series** | One labelled column in Pandas | `df["amount_npr"]` |
| **Silhouette score** | How well-separated clusters are (−1 to 1, higher is better) | Used to choose *k* |
| **SQL** | The language for asking databases questions | `SELECT * FROM invoices WHERE status = 'Late'` |
| **Standard deviation** | How far values typically are from the average | A big std means very mixed values |
| **Supervised learning** | Learning from examples **with answers** | Past loans labelled late/on-time |
| **Test set** | Data hidden from the model, used to check it fairly | The real exam paper |
| **Tidy data** | Each column = one variable, each row = one observation | — |
| **Training set** | Data the model learns from | Practice papers |
| **Unsupervised learning** | Finding patterns **without answers** | Grouping customers |
| **Variable** | A named box that stores a value | `price = 150` |
| **Vectorisation** | Doing a calculation on a whole array at once, without a loop | `bills * 1.10` |
| **Visualisation** | Showing data as a picture so patterns are easy to see | Any chart |
