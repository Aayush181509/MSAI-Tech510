# Bonus: Getting Data, Web Scraping & APIs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/b4_web_scraping.ipynb)

Data doesn't always arrive as a neat CSV. Sometimes you ask a website's API for it, and sometimes you carefully scrape it from a web page. In both cases, check that you're allowed to before you start.

<div class="admonition note" markdown="1">
<p class="admonition-title">Bonus topic</p>

This is a reference page. The course description mentions "data scraping", and CLO1 covers the data lifecycle, which starts with generating and collecting data. No session covers collecting data from the web, so this page does.

</div>

<div class="admonition note" markdown="1">
<p class="admonition-title">Learning goals</p>

By the end of this page you can:

- List the main ways to collect data and pick a sensible one.
- Explain the ethical and legal basics of scraping: robots.txt, terms of service, rate limits, personal data.
- Call a free API and turn its answer into a DataFrame and a chart.
- Scrape a practice website with `requests` and `BeautifulSoup`.
- Read an HTML table straight into pandas.

</div>

Every course dataset so far has been a ready-made CSV file. This page looks at where data comes from before it becomes a CSV.

## Setup


```python
# Setup: run this cell first (Shift + Enter). You don't need to understand it yet.
import os
import io
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup

DATA_URL = "https://raw.githubusercontent.com/Aayush181509/MSAI-Tech510/main/data/"

def load_data(name):
    """Load a course dataset: local copy if present, otherwise from GitHub (Colab)."""
    local_path = os.path.join("..", "data", name)
    return pd.read_csv(local_path if os.path.exists(local_path) else DATA_URL + name)

# A polite, generic name for our programme when we visit websites
HEADERS = {"User-Agent": "TECH510-classroom-demo (educational use)"}
print("Ready.")
```

    Ready.


## 1. Five ways to collect data

| Way | Example in Nepal | Effort | Notes |
|---|---|---|---|
| **Download a file** | CSV/Excel from the Nepal Rastra Bank or the National Statistics Office website | Easy | Always try this first |
| **API** | Weather forecast, exchange rates, a wallet's merchant report | Medium | Clean, structured, allowed by design |
| **Web scraping** | Copying prices from an online shop's pages | Harder | Check the rules first; pages change and break your code |
| **Surveys / Google Forms** | Asking Chitlang homestay guests to rate their stay | Medium | You design the questions; watch out for bias |
| **Sensors / machines** | Smart electricity meters, a shop's POS machine, GPS in a microbus | Varies | Huge amounts of data, often automatic |

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: API vs scraping</p>

Say you want to know what a restaurant sells. Using an **API** is like ordering from the menu: you ask for "one chicken thali" in the agreed way, and the kitchen hands you exactly that. The restaurant wants you to order like this.

**Scraping** is like standing outside and copying the menu board into your notebook by hand. It works, but it's slower, the board might change tomorrow, and the owner may not like it. So look for the menu (an API or a download) before you start copying the board.

</div>

## 2. Ethics and legality first

<div class="admonition danger" markdown="1">
<p class="admonition-title">Rules for polite data collection</p>

1. **Check robots.txt.** Most websites have a file at `/robots.txt` saying which pages robots may visit. Respect it.
2. **Read the terms of service.** Some sites forbid scraping. Being public doesn't automatically make it allowed.
3. **Go slowly.** Wait a second or more between requests. Hammering a small site can bring it down, a bit like 500 people rushing one kirana pasal at once.
4. **Leave personal data alone.** Don't collect names, phone numbers, photos or profiles of real people. In Nepal the Individual Privacy Act 2075 (2018) protects personal information.
5. **Use an API or official download** if one exists.
6. **Say who you are** with a simple User-Agent, and never pretend to be someone else.

</div>

Python can read a robots.txt file for us:


```python
from urllib.robotparser import RobotFileParser

robots = RobotFileParser()
robots.set_url("https://books.toscrape.com/robots.txt")
try:
    robots.read()
    print("May we visit the homepage?", robots.can_fetch("*", "https://books.toscrape.com/"))
except Exception as error:
    print("Could not read robots.txt (are you offline?):", error)
```

    May we visit the homepage? True


## 3. APIs: ordering from the menu

An **API** (Application Programming Interface) is a web address you send a question to. It replies with data, usually in **JSON** format, which is a set of labelled values much like a Python dictionary.

We'll use Open-Meteo, a free weather API that needs no account or key, and ask for the 7-day forecast for Chitlang (latitude 27.65, longitude 85.17).


```python
url = "https://api.open-meteo.com/v1/forecast"
params = {
    "latitude": 27.65,
    "longitude": 85.17,
    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
    "timezone": "Asia/Kathmandu",
}

try:
    response = requests.get(url, params=params, headers=HEADERS, timeout=10)
    response.raise_for_status()                  # stop here if the server said "error"
    data = response.json()                       # turn the JSON reply into a Python dictionary
    weather = pd.DataFrame(data["daily"])
    print("Live forecast downloaded from Open-Meteo.")
except Exception as error:
    print("Could not reach the API (offline?). Using a small built-in example instead.")
    print("   Reason:", type(error).__name__)
    weather = pd.DataFrame({
        "time": pd.date_range("2025-11-01", periods=7, freq="D").strftime("%Y-%m-%d"),
        "temperature_2m_max": [19.5, 20.1, 18.7, 17.9, 18.4, 19.0, 19.8],
        "temperature_2m_min": [7.2, 7.8, 6.9, 5.5, 5.9, 6.4, 7.0],
        "precipitation_sum": [0.0, 0.0, 1.2, 3.4, 0.0, 0.0, 0.1],
    })

weather
```

    Live forecast downloaded from Open-Meteo.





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
      <th>time</th>
      <th>temperature_2m_max</th>
      <th>temperature_2m_min</th>
      <th>precipitation_sum</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2026-11-28</td>
      <td>19.0</td>
      <td>6.9</td>
      <td>0.2</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2026-11-29</td>
      <td>18.7</td>
      <td>10.2</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2026-11-30</td>
      <td>17.7</td>
      <td>9.2</td>
      <td>0.6</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2026-12-01</td>
      <td>17.1</td>
      <td>8.9</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2026-12-02</td>
      <td>16.7</td>
      <td>8.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>2026-12-03</td>
      <td>17.9</td>
      <td>8.9</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>2026-12-04</td>
      <td>17.5</td>
      <td>9.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition tip" markdown="1">
<p class="admonition-title">What just happened?</p>

`requests.get(...)` sent our order (the URL plus `params`) to the API, and `timeout=10` told it to give up after 10 seconds so the notebook never hangs. `.json()` unpacked the reply, and `pd.DataFrame(...)` turned it into a table. If there's no internet, the `try/except` catches the error and we use a small example table instead of crashing.

</div>


```python
weather = weather.rename(columns={
    "time": "date", "temperature_2m_max": "max_c",
    "temperature_2m_min": "min_c", "precipitation_sum": "rain_mm"})

plt.figure(figsize=(8, 4))
plt.plot(weather["date"], weather["max_c"], marker="o", label="Max temperature")
plt.plot(weather["date"], weather["min_c"], marker="o", label="Min temperature")
plt.title("7-day weather forecast for Chitlang")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()
```


    
![png](b4_web_scraping_files/b4_web_scraping_9_0.png)
    


A homestay owner could plan around this: extra blankets and hot jhol momo on cold nights, and indoor activities instead of Kulekhani boating on rainy days.

### Exercise

Change the latitude and longitude to Pokhara (28.21, 83.99) and get its forecast. Which place will be warmer this week?


```python
# Write your code below
# Hint: copy the API cell, change params["latitude"] and params["longitude"]


```

<details markdown="1">
<summary>Show answer</summary>

```py
params_pokhara = dict(params, latitude=28.21, longitude=83.99)
r = requests.get(url, params=params_pokhara, headers=HEADERS, timeout=10)
pokhara = pd.DataFrame(r.json()["daily"])
print("Chitlang average max:", weather["max_c"].mean())
print("Pokhara  average max:", pokhara["temperature_2m_max"].mean())
```

Pokhara is lower in altitude than Chitlang, so it is usually warmer.

</details>

## 4. How a web page is built: HTML

<div class="admonition analogy" markdown="1">
<p class="admonition-title">Think of it this way: the labelled store room</p>

A web page's code, **HTML**, is like the store room of a big, well-organised kirana pasal. Everything sits in labelled boxes, and boxes sit inside bigger boxes. `<h3>` is a box labelled "small heading", `<p class="price_color">` is a paragraph box of the kind "price_color", and `<a href="...">` is a link.

**Scraping** means sending a helper into the store room with instructions like "bring me what's inside every box labelled price_color". **BeautifulSoup** is that helper.

</div>


```python
# A tiny piece of HTML, written by hand, to practise on (no internet needed)
html = """
<div class="shop">
  <h3>Chitlang Kiwi Wine</h3>  <p class="price_color">NPR 1200</p>
  <h3>Local Cheese</h3>        <p class="price_color">NPR 650</p>
  <h3>Strawberry Jam</h3>      <p class="price_color">NPR 350</p>
</div>
"""
soup = BeautifulSoup(html, "html.parser")

names = [tag.get_text() for tag in soup.find_all("h3")]
prices = [tag.get_text() for tag in soup.find_all("p", class_="price_color")]
print(names)
print(prices)
```

    ['Chitlang Kiwi Wine', 'Local Cheese', 'Strawberry Jam']
    ['NPR 1200', 'NPR 650', 'NPR 350']


<div class="admonition tip" markdown="1">
<p class="admonition-title">Tip: look at the HTML of any page</p>

In Chrome, right-click on any part of a web page and choose Inspect. You'll see the tags behind it, and that's how you find which tag holds the data you want.

</div>

## 5. Scraping a practice website

books.toscrape.com is a fake bookshop built for people to practise scraping on, so this kind of exercise is exactly what it's for. We'll collect the title, price and star rating of the 20 books on page 1.


```python
page_url = "https://books.toscrape.com/"

try:
    page = requests.get(page_url, headers=HEADERS, timeout=10)
    page.raise_for_status()
    soup = BeautifulSoup(page.content, "html.parser")
    books_html = soup.find_all("article", class_="product_pod")   # one box per book
    print("Downloaded the page. Books found:", len(books_html))
except Exception as error:
    print("Could not reach the website (offline?). We'll use a built-in example below.")
    print("   Reason:", type(error).__name__)
    books_html = []
```

    Downloaded the page. Books found: 20


Each book sits inside an `<article class="product_pod">` box. Inside that, the title is in the `title` attribute of the `<a>` inside `<h3>`, the price is in `<p class="price_color">`, and the rating is a class name such as `star-rating Three`.


```python
word_to_number = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

rows = []
for book in books_html:
    title = book.h3.a["title"]
    price_text = book.find("p", class_="price_color").get_text()
    rating_word = book.find("p", class_="star-rating")["class"][1]
    rows.append({"title": title, "price_text": price_text, "rating": word_to_number[rating_word]})

books = pd.DataFrame(rows)

if books.empty:   # offline fallback: a few real-looking rows
    books = pd.DataFrame({
        "title": ["A Light in the Attic", "Tipping the Velvet", "Soumission", "Sharp Objects",
                  "Sapiens: A Brief History of Humankind", "The Requiem Red"],
        "price_text": ["£51.77", "£53.74", "£50.10", "£47.82", "£54.23", "£22.65"],
        "rating": [3, 1, 1, 4, 5, 1],
    })

books.head()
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
      <th>title</th>
      <th>price_text</th>
      <th>rating</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>A Light in the Attic</td>
      <td>£51.77</td>
      <td>3</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Tipping the Velvet</td>
      <td>£53.74</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Soumission</td>
      <td>£50.10</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sharp Objects</td>
      <td>£47.82</td>
      <td>4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Sapiens: A Brief History of Humankind</td>
      <td>£54.23</td>
      <td>5</td>
    </tr>
  </tbody>
</table>
</div>



Scraped data is almost always messy text. The price "£51.77" is a string, not a number, so we clean it the same way as in Session 1.3.


```python
# Keep only digits and the decimal point, then convert to a number
books["price_gbp"] = books["price_text"].str.replace(r"[^0-9.]", "", regex=True).astype(float)
books[["title", "price_gbp", "rating"]].head()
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
      <th>title</th>
      <th>price_gbp</th>
      <th>rating</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>A Light in the Attic</td>
      <td>51.77</td>
      <td>3</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Tipping the Velvet</td>
      <td>53.74</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Soumission</td>
      <td>50.10</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sharp Objects</td>
      <td>47.82</td>
      <td>4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Sapiens: A Brief History of Humankind</td>
      <td>54.23</td>
      <td>5</td>
    </tr>
  </tbody>
</table>
</div>




```python
print("Number of books   :", len(books))
print("Average price (£) :", round(books["price_gbp"].mean(), 2))
books.groupby("rating")["price_gbp"].agg(["count", "mean"]).round(2)
```

    Number of books   : 20
    Average price (£) : 38.05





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
      <th>count</th>
      <th>mean</th>
    </tr>
    <tr>
      <th>rating</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>6</td>
      <td>40.02</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>36.83</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>42.32</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>31.10</td>
    </tr>
    <tr>
      <th>5</th>
      <td>4</td>
      <td>39.75</td>
    </tr>
  </tbody>
</table>
</div>



<div class="admonition predict" markdown="1">
<p class="admonition-title">Before you run it</p>

Do you think 5-star books cost more than 1-star books on this site? Look at the table above, then make the chart.

</div>


```python
avg_by_rating = books.groupby("rating")["price_gbp"].mean()

plt.figure(figsize=(7, 4))
plt.bar(avg_by_rating.index.astype(str), avg_by_rating.values, color="#55A868")
plt.title("Average book price by star rating (books.toscrape.com, page 1)")
plt.xlabel("Star rating")
plt.ylabel("Average price (£)")
plt.show()
```


    
![png](b4_web_scraping_files/b4_web_scraping_24_0.png)
    


<div class="admonition tip" markdown="1">
<p class="admonition-title">Scraping more than one page politely</p>

To scrape pages 2, 3, 4 and so on, loop over URLs like `https://books.toscrape.com/catalogue/page-2.html` and put `time.sleep(1)` inside the loop so you wait a second between requests. That's a **rate limit** you set for yourself.

</div>

### Exercise

Using the `books` DataFrame, find the most expensive book and the number of books with 4 or more stars.


```python
# Write your code below


```

<details markdown="1">
<summary>Show answer</summary>

```py
print(books.sort_values("price_gbp", ascending=False).iloc[0][["title", "price_gbp"]])
print("4+ stars:", (books["rating"] >= 4).sum())
```

</details>

## 6. Reading HTML tables directly with pandas

Many websites, including Wikipedia and government sites, show data in HTML tables (`<table>`), and `pd.read_html` can turn those straight into DataFrames. Here we practise on a table saved as text, so no internet is needed.


```python
table_html = """
<table>
  <tr><th>Province</th><th>Capital</th><th>Districts</th></tr>
  <tr><td>Koshi</td><td>Biratnagar</td><td>14</td></tr>
  <tr><td>Madhesh</td><td>Janakpur</td><td>8</td></tr>
  <tr><td>Bagmati</td><td>Hetauda</td><td>13</td></tr>
  <tr><td>Gandaki</td><td>Pokhara</td><td>11</td></tr>
  <tr><td>Lumbini</td><td>Deukhuri</td><td>12</td></tr>
  <tr><td>Karnali</td><td>Birendranagar</td><td>10</td></tr>
  <tr><td>Sudurpashchim</td><td>Godawari</td><td>9</td></tr>
</table>
"""

try:
    provinces = pd.read_html(io.StringIO(table_html))[0]   # read_html returns a LIST of tables
    print("Read with pd.read_html")
except ImportError:
    # read_html needs the 'lxml' helper library. Colab has it; if yours doesn't, use BeautifulSoup.
    soup = BeautifulSoup(table_html, "html.parser")
    cells = [[c.get_text() for c in tr.find_all(["th", "td"])] for tr in soup.find_all("tr")]
    provinces = pd.DataFrame(cells[1:], columns=cells[0])
    provinces["Districts"] = provinces["Districts"].astype(int)
    print("Read with BeautifulSoup (lxml not installed)")

provinces
```

    Read with pd.read_html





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
      <th>Province</th>
      <th>Capital</th>
      <th>Districts</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Koshi</td>
      <td>Biratnagar</td>
      <td>14</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Madhesh</td>
      <td>Janakpur</td>
      <td>8</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Bagmati</td>
      <td>Hetauda</td>
      <td>13</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Gandaki</td>
      <td>Pokhara</td>
      <td>11</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Lumbini</td>
      <td>Deukhuri</td>
      <td>12</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Karnali</td>
      <td>Birendranagar</td>
      <td>10</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Sudurpashchim</td>
      <td>Godawari</td>
      <td>9</td>
    </tr>
  </tbody>
</table>
</div>




```python
print("Total districts in Nepal:", provinces["Districts"].sum())
```

    Total districts in Nepal: 77


On a real page you'd write `pd.read_html("https://...")` and pick the right table from the list it returns.

## Class activity: Human scraper

<div class="admonition activity" markdown="1">
<p class="admonition-title">In class (15 minutes, groups of 4)</p>

I'll hand out a printed page from a local online shop's catalogue (or the books.toscrape.com page). In each group, one of you is the browser and holds the page, one is BeautifulSoup and finds the boxes, one is the cleaner who turns "Rs. 1,200" into 1200, and one is pandas and writes the final table on the board.

The first group to produce a correct table of 10 products with name, price (as a number) and rating wins. Afterwards we'll discuss which step was slowest, what would break if the shop redesigned its page tomorrow, and whether an API would be better.

</div>

## Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">Watch out for</p>

- Leaving out the timeout, so your notebook can hang forever. Always pass `timeout=10`.
- Leaving out `try/except`, so one dropped connection crashes the whole notebook.
- Sending too many requests too fast. You may get blocked, and it's rude. Add `time.sleep(1)`.
- Doing maths on scraped text ("£51.77", "Rs. 1,200") before cleaning it.
- Scraping personal data or ignoring a site's terms of service.
- Expecting a scraper to keep working. When the website changes its HTML next month, your code breaks, so scrapers need maintenance.

</div>

## Check your understanding

**1.** Explain the difference between an API and scraping using the restaurant analogy.

<details markdown="1">
<summary>Show answer</summary>

An API is ordering from the menu: you ask in the agreed format and get exactly what you ordered. Scraping is copying the menu board by hand: slower, fragile and not always welcome.

</details>

**2.** Name three things to check before scraping a website.

<details markdown="1">
<summary>Show answer</summary>

Its **robots.txt**, its **terms of service**, and whether there is an **API or official download** instead. Also: do not collect personal data, and go slowly.

</details>

**3.** What format do most APIs return, and how do we turn it into a DataFrame?

<details markdown="1">
<summary>Show answer</summary>

**JSON**. Use `response.json()` to get a Python dictionary, then `pd.DataFrame(...)` on the part you need.

</details>

**4.** Why do we wrap network code in `try/except`?

<details markdown="1">
<summary>Show answer</summary>

So that if the internet or the website is down, the notebook shows a friendly message and uses fallback data instead of crashing.

</details>

## Using this in your project

- [ ] Write one sentence about where your data came from (download, API, scraping, survey) and why that method suited it.
- [ ] If you used an API or scraping, show the robots.txt or terms check, use a timeout, and add a fallback such as a saved CSV copy.
- [ ] Save a copy of the collected data with `df.to_csv("my_data.csv", index=False)` so your analysis still works if the website changes.
- [ ] Confirm that you collected no personal data.

## Further reading

- [Open-Meteo API docs](https://open-meteo.com/en/docs): try other variables such as humidity or wind.
- [Beautiful Soup documentation](https://www.crummy.com/software/BeautifulSoup/bs4/doc/).
- [Toscrape.com](https://toscrape.com/): two practice sites built for learning to scrape.
- [Public APIs list (GitHub)](https://github.com/public-apis/public-apis): hundreds of free APIs to explore.

## Vocabulary

| Word | Plain meaning |
|---|---|
| API | A web address that returns data when you ask in the agreed format (the menu) |
| JSON | A text format of labelled values, like a Python dictionary |
| Web scraping | Collecting data from a web page's HTML with code |
| HTML | The code of a web page, made of labelled boxes (tags) |
| Tag | One labelled box in HTML, such as `<h3>` or `<p>` |
| BeautifulSoup | A Python library that finds tags inside HTML |
| robots.txt | A file that tells robots which pages they may visit |
| Rate limit | A cap on how fast or how often you send requests |
| Timeout | How long to wait for a reply before giving up |
