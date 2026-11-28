# Bonus — Interactive Dashboards: Plotly, Streamlit & Power BI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayush181509/MSAI-Tech510/blob/main/notebooks/b5_interactive_dashboards.ipynb)

**Big idea:** A static chart answers one question. An **interactive dashboard** lets your manager ask their *own* questions: hover for details, filter by month, zoom into Dashain season, without asking you to re-run any code.

<div class="admonition note" markdown="1">
<p class="admonition-title">📌 Bonus topic</p>

This is a **bonus / reference page**. **CLO6** says you will "develop interactive dashboards using **Plotly or Streamlit**, and analytics with **Power BI**", but no session covers these tools. This page builds on the Matplotlib and Seaborn sessions of **Module 2** and gives you everything you need to build a dashboard for your project.

</div>

<div class="admonition note" markdown="1">
<p class="admonition-title">🎯 Learning goals</p>

By the end of this page you can:

- Make interactive **bar, line and scatter charts** with **Plotly Express**, including hover details and an animation.
- Explain what **Streamlit** is, read a small dashboard app, and know how to run and share it.
- Follow the **Power BI** click-path from a CSV to a published report, and map each step to pandas ideas you know.
- Apply a **dashboard design checklist**.

</div>

🧭 **Where we are:** In Module 2 you made charts with Matplotlib and Seaborn. They are pictures. Today the charts come alive.

## ▶️ Setup


```python
# ▶️ SETUP — just run this cell (Shift + Enter). No need to understand it yet.
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio

# Show Plotly charts as interactive web content (works in Colab, Jupyter and on the course website)
pio.renderers.default = "notebook_connected"

DATA_URL = "https://raw.githubusercontent.com/Aayush181509/MSAI-Tech510/main/data/"

def load_data(name):
    """Load a course dataset: local copy if present, otherwise from GitHub (Colab)."""
    local_path = os.path.join("..", "data", name)
    return pd.read_csv(local_path if os.path.exists(local_path) else DATA_URL + name)

homestay = load_data("chitlang_homestay.csv")
momo = load_data("momo_shop_sales.csv")
print("Ready!", len(homestay), "homestay bookings and", len(momo), "momo sales rows.")
```

    Ready! 700 homestay bookings and 1460 momo sales rows.


## 1. What makes a chart "interactive"?

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: printed bus timetable vs a ride app</p>

A **static chart** is like the printed microbus timetable stuck on the wall at Ratnapark: useful, but it shows the same thing to everyone.

An **interactive dashboard** is like a ride app (Pathao, inDrive) on your phone: you **tap** for details, **filter** to your route, **zoom** the map. Same data, but every person can explore their own question.

</div>

| Tool | What it is | Best for |
|---|---|---|
| **Plotly** | A Python library for interactive charts | Interactive charts inside notebooks and web pages |
| **Streamlit** | A Python library that turns a script into a web app | Sharing an analysis as a small website with filters |
| **Power BI** | Microsoft's point-and-click BI (business intelligence) tool | Company dashboards, no coding needed |

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Try this on every chart below</p>

**Hover** over bars and points. **Drag** to zoom into an area, **double-click** to zoom out. **Click a legend item** to hide or show it. Use the small toolbar at the top right to save the chart as a PNG.

</div>

## 2. Plotly Express: interactive bar chart

**Plotly Express** (`px`) makes a full interactive chart in one line, and its commands look very similar to Seaborn's.


```python
# Total revenue per room type
revenue_by_room = homestay.groupby("room_type", as_index=False)["total_bill_npr"].sum()
revenue_by_room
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
      <th>room_type</th>
      <th>total_bill_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Deluxe</td>
      <td>2002280.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Family Cottage</td>
      <td>2352030.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Standard</td>
      <td>2140610.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
fig = px.bar(
    revenue_by_room,
    x="room_type",
    y="total_bill_npr",
    color="room_type",
    title="Chitlang homestays: total revenue by room type (2025)",
    labels={"room_type": "Room type", "total_bill_npr": "Total revenue (NPR)"},
)
fig.show()
```


<script>
window.PlotlyConfig = {MathJaxConfig: 'local'};
if (window.MathJax && window.MathJax.Hub && window.MathJax.Hub.Config) {window.MathJax.Hub.Config({SVG: {font: "STIX-Web"}});}
</script>
<script type="module">import "https://cdn.plot.ly/plotly-4.1.1.min"</script>




<div style="height:525px; width:100%;">            <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"></script><script>if (window.MathJax && window.MathJax.Hub && window.MathJax.Hub.Config) {window.MathJax.Hub.Config({SVG: {font: "STIX-Web"}});}</script>                <script>window.PlotlyConfig = {MathJaxConfig: 'local'};</script>
        <script charset="utf-8" src="https://cdn.plot.ly/plotly-4.1.1.min.js" integrity="sha256-O24V1F27f8pb0glCkelh3cVHLNiHAJ5gCaVtq2aNch8=" crossorigin="anonymous"></script>                <div id="4a90f78f-3ebb-4d82-8e4a-a1c8e530878f" class="plotly-graph-div" style="height:100%; width:100%;"></div>            <script>                window.PLOTLYENV=window.PLOTLYENV || {};                                if (document.getElementById("4a90f78f-3ebb-4d82-8e4a-a1c8e530878f")) {                    Plotly.newPlot(                        "4a90f78f-3ebb-4d82-8e4a-a1c8e530878f",                        [{"hovertemplate":"Room type=%{x}\u003cbr\u003eTotal revenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Deluxe","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Deluxe","orientation":"v","showlegend":true,"textposition":"auto","x":["Deluxe"],"xaxis":"x","y":{"dtype":"f8","bdata":"AAAAAGiNPkE="},"yaxis":"y","type":"bar"},{"hovertemplate":"Room type=%{x}\u003cbr\u003eTotal revenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Family Cottage","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Family Cottage","orientation":"v","showlegend":true,"textposition":"auto","x":["Family Cottage"],"xaxis":"x","y":{"dtype":"f8","bdata":"AAAAAM\u002fxQUE="},"yaxis":"y","type":"bar"},{"hovertemplate":"Room type=%{x}\u003cbr\u003eTotal revenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Standard","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Standard","orientation":"v","showlegend":true,"textposition":"auto","x":["Standard"],"xaxis":"x","y":{"dtype":"f8","bdata":"AAAAAOFUQEE="},"yaxis":"y","type":"bar"}],                        {"template":{"data":{"histogram2dcontour":[{"type":"histogram2dcontour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"choropleth":[{"type":"choropleth","colorbar":{"outlinewidth":0,"ticks":""}}],"histogram2d":[{"type":"histogram2d","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"heatmap":[{"type":"heatmap","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"contourcarpet":[{"type":"contourcarpet","colorbar":{"outlinewidth":0,"ticks":""}}],"contour":[{"type":"contour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"surface":[{"type":"surface","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"mesh3d":[{"type":"mesh3d","colorbar":{"outlinewidth":0,"ticks":""}}],"scatter":[{"fillpattern":{"fillmode":"overlay","size":10,"solidity":0.2},"type":"scatter"}],"parcoords":[{"type":"parcoords","line":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolargl":[{"type":"scatterpolargl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"bar":[{"error_x":{"color":"#2a3f5f"},"error_y":{"color":"#2a3f5f"},"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"bar"}],"scattergeo":[{"type":"scattergeo","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolar":[{"type":"scatterpolar","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"histogram":[{"marker":{"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"histogram"}],"scattergl":[{"type":"scattergl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatter3d":[{"type":"scatter3d","line":{"colorbar":{"outlinewidth":0,"ticks":""}},"marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattermap":[{"type":"scattermap","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterternary":[{"type":"scatterternary","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattercarpet":[{"type":"scattercarpet","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"carpet":[{"aaxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"baxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"type":"carpet"}],"table":[{"cells":{"fill":{"color":"#EBF0F8"},"line":{"color":"white"}},"header":{"fill":{"color":"#C8D4E3"},"line":{"color":"white"}},"type":"table"}],"barpolar":[{"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"barpolar"}],"pie":[{"automargin":true,"type":"pie"}]},"layout":{"autotypenumbers":"strict","colorway":["#636efa","#EF553B","#00cc96","#ab63fa","#FFA15A","#19d3f3","#FF6692","#B6E880","#FF97FF","#FECB52"],"font":{"color":"#2a3f5f"},"hovermode":"closest","hoverlabel":{"align":"left"},"paper_bgcolor":"white","plot_bgcolor":"#E5ECF6","polar":{"bgcolor":"#E5ECF6","angularaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"radialaxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"ternary":{"bgcolor":"#E5ECF6","aaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"baxis":{"gridcolor":"white","linecolor":"white","ticks":""},"caxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"coloraxis":{"colorbar":{"outlinewidth":0,"ticks":""}},"colorscale":{"sequential":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"sequentialminus":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"diverging":[[0,"#8e0152"],[0.1,"#c51b7d"],[0.2,"#de77ae"],[0.3,"#f1b6da"],[0.4,"#fde0ef"],[0.5,"#f7f7f7"],[0.6,"#e6f5d0"],[0.7,"#b8e186"],[0.8,"#7fbc41"],[0.9,"#4d9221"],[1,"#276419"]]},"xaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"yaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"scene":{"xaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"yaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"zaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2}},"shapedefaults":{"line":{"color":"#2a3f5f"}},"annotationdefaults":{"arrowcolor":"#2a3f5f","arrowhead":0,"arrowwidth":1},"geo":{"bgcolor":"white","landcolor":"#E5ECF6","subunitcolor":"white","showland":true,"showlakes":true,"lakecolor":"white"},"title":{"x":0.05}}},"xaxis":{"anchor":"y","domain":[0.0,1.0],"title":{"text":"Room type"},"categoryorder":"array","categoryarray":["Deluxe","Family Cottage","Standard"]},"yaxis":{"anchor":"x","domain":[0.0,1.0],"title":{"text":"Total revenue (NPR)"}},"legend":{"title":{"text":"Room type"},"tracegroupgap":0},"title":{"text":"Chitlang homestays: total revenue by room type (2025)"},"barmode":"relative"},                        {"responsive": true}                    ).then(function(){

var gd = document.getElementById('4a90f78f-3ebb-4d82-8e4a-a1c8e530878f');
var x = new MutationObserver(function (mutations, observer) {{
        var display = window.getComputedStyle(gd).display;
        if (!display || display === 'none') {{
            console.log([gd, 'removed!']);
            Plotly.purge(gd);
            observer.disconnect();
        }}
}});

// Listen for the removal of the full notebook cells
var notebookContainer = gd.closest('#notebook-container');
if (notebookContainer) {{
    x.observe(notebookContainer, {childList: true});
}}

// Listen for the clearing of the current output cell
var outputEl = gd.closest('.output');
if (outputEl) {{
    x.observe(outputEl, {childList: true});
}}

                        })                };            </script>        </div>


<div class="admonition predict" markdown="1">
<p class="admonition-title">🤔 Predict before you run</p>

Standard rooms are the cheapest. Do you think they still bring in the **most** money in total? Why might that be?

</div>

## 3. Interactive line chart: monthly momo revenue


```python
# Turn the date text into a real date, then make a "month" column
momo["date"] = pd.to_datetime(momo["date"])
momo["month"] = momo["date"].dt.to_period("M").astype(str)

monthly = momo.groupby(["month", "momo_type"], as_index=False)["revenue_npr"].sum()
monthly.head()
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
      <th>month</th>
      <th>momo_type</th>
      <th>revenue_npr</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2025-01</td>
      <td>Buff</td>
      <td>703360</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2025-01</td>
      <td>Chicken</td>
      <td>712800</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2025-01</td>
      <td>Jhol</td>
      <td>640980</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2025-01</td>
      <td>Veg</td>
      <td>351680</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2025-02</td>
      <td>Buff</td>
      <td>631680</td>
    </tr>
  </tbody>
</table>
</div>




```python
fig = px.line(
    monthly,
    x="month",
    y="revenue_npr",
    color="momo_type",
    markers=True,
    title="Monthly momo revenue by type: jhol momo loves the winter",
    labels={"month": "Month", "revenue_npr": "Revenue (NPR)", "momo_type": "Momo type"},
)
fig.show()
```


<div style="height:525px; width:100%;">            <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"></script><script>if (window.MathJax && window.MathJax.Hub && window.MathJax.Hub.Config) {window.MathJax.Hub.Config({SVG: {font: "STIX-Web"}});}</script>                <script>window.PlotlyConfig = {MathJaxConfig: 'local'};</script>
        <script charset="utf-8" src="https://cdn.plot.ly/plotly-4.1.1.min.js" integrity="sha256-O24V1F27f8pb0glCkelh3cVHLNiHAJ5gCaVtq2aNch8=" crossorigin="anonymous"></script>                <div id="c87aec5f-22fe-404a-bec8-554347ac1d3e" class="plotly-graph-div" style="height:100%; width:100%;"></div>            <script>                window.PLOTLYENV=window.PLOTLYENV || {};                                if (document.getElementById("c87aec5f-22fe-404a-bec8-554347ac1d3e")) {                    Plotly.newPlot(                        "c87aec5f-22fe-404a-bec8-554347ac1d3e",                        [{"hovertemplate":"Momo type=Buff\u003cbr\u003eMonth=%{x}\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","line":{"color":"#636efa","dash":"solid"},"marker":{"symbol":"circle"},"mode":"lines+markers","name":"Buff","orientation":"v","showlegend":true,"x":["2025-01","2025-02","2025-03","2025-04","2025-05","2025-06","2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"],"xaxis":"x","y":{"dtype":"i4","bdata":"gLsKAICjCQDA2goAoJcJAKDiCQAgYwkAQD4JAMCpCQCgvwkAoDYLACBcCwCAwAoA"},"yaxis":"y","type":"scatter"},{"hovertemplate":"Momo type=Chicken\u003cbr\u003eMonth=%{x}\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","line":{"color":"#EF553B","dash":"solid"},"marker":{"symbol":"circle"},"mode":"lines+markers","name":"Chicken","orientation":"v","showlegend":true,"x":["2025-01","2025-02","2025-03","2025-04","2025-05","2025-06","2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"],"xaxis":"x","y":{"dtype":"i4","bdata":"YOAKAMBZCQCo8wkAUPcIAJAWCQBAtwgA0AMJAHhMCQD4PwkAQA8LAHC2CwCANAoA"},"yaxis":"y","type":"scatter"},{"hovertemplate":"Momo type=Jhol\u003cbr\u003eMonth=%{x}\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","line":{"color":"#00cc96","dash":"solid"},"marker":{"symbol":"circle"},"mode":"lines+markers","name":"Jhol","orientation":"v","showlegend":true,"x":["2025-01","2025-02","2025-03","2025-04","2025-05","2025-06","2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"],"xaxis":"x","y":{"dtype":"i4","bdata":"1McJACyACAAgEwkA5LkHANzRBgAoHQYAtFQGAPimBgAo0QYA3EcJAMRtCgCcwwkA"},"yaxis":"y","type":"scatter"},{"hovertemplate":"Momo type=Veg\u003cbr\u003eMonth=%{x}\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","line":{"color":"#ab63fa","dash":"solid"},"marker":{"symbol":"circle"},"mode":"lines+markers","name":"Veg","orientation":"v","showlegend":true,"x":["2025-01","2025-02","2025-03","2025-04","2025-05","2025-06","2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"],"xaxis":"x","y":{"dtype":"i4","bdata":"wF0FADjXBACU+AQAgJQEAJybBAC0MwQAEDIEANxvBAAcRAQAyK8FAPAxBgAUcwUA"},"yaxis":"y","type":"scatter"}],                        {"template":{"data":{"histogram2dcontour":[{"type":"histogram2dcontour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"choropleth":[{"type":"choropleth","colorbar":{"outlinewidth":0,"ticks":""}}],"histogram2d":[{"type":"histogram2d","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"heatmap":[{"type":"heatmap","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"contourcarpet":[{"type":"contourcarpet","colorbar":{"outlinewidth":0,"ticks":""}}],"contour":[{"type":"contour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"surface":[{"type":"surface","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"mesh3d":[{"type":"mesh3d","colorbar":{"outlinewidth":0,"ticks":""}}],"scatter":[{"fillpattern":{"fillmode":"overlay","size":10,"solidity":0.2},"type":"scatter"}],"parcoords":[{"type":"parcoords","line":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolargl":[{"type":"scatterpolargl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"bar":[{"error_x":{"color":"#2a3f5f"},"error_y":{"color":"#2a3f5f"},"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"bar"}],"scattergeo":[{"type":"scattergeo","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolar":[{"type":"scatterpolar","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"histogram":[{"marker":{"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"histogram"}],"scattergl":[{"type":"scattergl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatter3d":[{"type":"scatter3d","line":{"colorbar":{"outlinewidth":0,"ticks":""}},"marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattermap":[{"type":"scattermap","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterternary":[{"type":"scatterternary","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattercarpet":[{"type":"scattercarpet","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"carpet":[{"aaxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"baxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"type":"carpet"}],"table":[{"cells":{"fill":{"color":"#EBF0F8"},"line":{"color":"white"}},"header":{"fill":{"color":"#C8D4E3"},"line":{"color":"white"}},"type":"table"}],"barpolar":[{"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"barpolar"}],"pie":[{"automargin":true,"type":"pie"}]},"layout":{"autotypenumbers":"strict","colorway":["#636efa","#EF553B","#00cc96","#ab63fa","#FFA15A","#19d3f3","#FF6692","#B6E880","#FF97FF","#FECB52"],"font":{"color":"#2a3f5f"},"hovermode":"closest","hoverlabel":{"align":"left"},"paper_bgcolor":"white","plot_bgcolor":"#E5ECF6","polar":{"bgcolor":"#E5ECF6","angularaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"radialaxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"ternary":{"bgcolor":"#E5ECF6","aaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"baxis":{"gridcolor":"white","linecolor":"white","ticks":""},"caxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"coloraxis":{"colorbar":{"outlinewidth":0,"ticks":""}},"colorscale":{"sequential":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"sequentialminus":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"diverging":[[0,"#8e0152"],[0.1,"#c51b7d"],[0.2,"#de77ae"],[0.3,"#f1b6da"],[0.4,"#fde0ef"],[0.5,"#f7f7f7"],[0.6,"#e6f5d0"],[0.7,"#b8e186"],[0.8,"#7fbc41"],[0.9,"#4d9221"],[1,"#276419"]]},"xaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"yaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"scene":{"xaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"yaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"zaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2}},"shapedefaults":{"line":{"color":"#2a3f5f"}},"annotationdefaults":{"arrowcolor":"#2a3f5f","arrowhead":0,"arrowwidth":1},"geo":{"bgcolor":"white","landcolor":"#E5ECF6","subunitcolor":"white","showland":true,"showlakes":true,"lakecolor":"white"},"title":{"x":0.05}}},"xaxis":{"anchor":"y","domain":[0.0,1.0],"title":{"text":"Month"}},"yaxis":{"anchor":"x","domain":[0.0,1.0],"title":{"text":"Revenue (NPR)"}},"legend":{"title":{"text":"Momo type"},"tracegroupgap":0},"title":{"text":"Monthly momo revenue by type: jhol momo loves the winter"}},                        {"responsive": true}                    ).then(function(){

var gd = document.getElementById('c87aec5f-22fe-404a-bec8-554347ac1d3e');
var x = new MutationObserver(function (mutations, observer) {{
        var display = window.getComputedStyle(gd).display;
        if (!display || display === 'none') {{
            console.log([gd, 'removed!']);
            Plotly.purge(gd);
            observer.disconnect();
        }}
}});

// Listen for the removal of the full notebook cells
var notebookContainer = gd.closest('#notebook-container');
if (notebookContainer) {{
    x.observe(notebookContainer, {childList: true});
}}

// Listen for the clearing of the current output cell
var outputEl = gd.closest('.output');
if (outputEl) {{
    x.observe(outputEl, {childList: true});
}}

                        })                };            </script>        </div>


**What this tells us:** hover over a point to see the exact month and revenue. Click "Jhol" in the legend to hide it and compare the other types more easily.

## 4. Scatter plot with rich hover details

The hover box can show extra columns, which is great for spotting interesting individual bookings.


```python
fig = px.scatter(
    homestay,
    x="price_per_night_npr",
    y="rating",
    color="room_type",
    size="guests",
    hover_data=["booking_id", "guest_origin", "booking_channel", "nights"],
    title="Price per night vs guest rating (bubble size = number of guests)",
    labels={"price_per_night_npr": "Price per night (NPR)", "rating": "Guest rating (1–5)",
            "room_type": "Room type"},
)
fig.show()
```


<div style="height:525px; width:100%;">            <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"></script><script>if (window.MathJax && window.MathJax.Hub && window.MathJax.Hub.Config) {window.MathJax.Hub.Config({SVG: {font: "STIX-Web"}});}</script>                <script>window.PlotlyConfig = {MathJaxConfig: 'local'};</script>
        <script charset="utf-8" src="https://cdn.plot.ly/plotly-4.1.1.min.js" integrity="sha256-O24V1F27f8pb0glCkelh3cVHLNiHAJ5gCaVtq2aNch8=" crossorigin="anonymous"></script>                <div id="3b31d08b-fd7d-4bd0-b534-4a33d6d2f005" class="plotly-graph-div" style="height:100%; width:100%;"></div>            <script>                window.PLOTLYENV=window.PLOTLYENV || {};                                if (document.getElementById("3b31d08b-fd7d-4bd0-b534-4a33d6d2f005")) {                    Plotly.newPlot(                        "3b31d08b-fd7d-4bd0-b534-4a33d6d2f005",                        [{"customdata":[["CH-2401","India","Booking Website",5],["CH-2594","Kathmandu Valley","Facebook",3],["CH-2653","Other International","Facebook",2],["CH-2387","Other Nepal","Facebook",2],["CH-2548","Kathmandu Valley","Phone",1],["CH-2581","Other Nepal","Phone",1],["CH-2040","Other Nepal","Phone",1],["CH-2626","Other Nepal","Booking Website",2],["CH-2690","Kathmandu Valley","Phone",1],["CH-2691","Kathmandu Valley","Phone",1],["CH-2492","India","Walk-in",2],["CH-2607","Other Nepal","Walk-in",3],["CH-2026","India","Booking Website",3],["CH-2194","Other International","Phone",2],["CH-2601","Kathmandu Valley","Facebook",2],["CH-2213","Other International","Facebook",1],["CH-2234","Kathmandu Valley","Phone",2],["CH-2697","Other Nepal","Facebook",2],["CH-2296","Kathmandu Valley","Walk-in",1],["CH-2047","India","Facebook",2],["CH-2094","Kathmandu Valley","Booking Website",2],["CH-2522","Kathmandu Valley","Phone",1],["CH-2009","Kathmandu Valley","Booking Website",3],["CH-2668","India","Walk-in",2],["CH-2459","Kathmandu Valley","Facebook",1],["CH-2230","India","Walk-in",3],["CH-2168","Kathmandu Valley","Phone",3],["CH-2628","Kathmandu Valley","Facebook",5],["CH-2478","Other Nepal","Facebook",3],["CH-2404","Kathmandu Valley","Facebook",2],["CH-2627","Other International","Facebook",3],["CH-2343","Kathmandu Valley","Facebook",3],["CH-2095","Kathmandu Valley","Facebook",2],["CH-2043","India","Phone",3],["CH-2131","Other Nepal","Walk-in",3],["CH-2620","Kathmandu Valley","Phone",2],["CH-2138","Kathmandu Valley","Phone",4],["CH-2499","India","Phone",3],["CH-2476","Kathmandu Valley","Phone",1],["CH-2579","Kathmandu Valley","Phone",2],["CH-2089","Other Nepal","Facebook",1],["CH-2392","Other Nepal","Phone",3],["CH-2643","Other Nepal","Phone",2],["CH-2031","Kathmandu Valley","Phone",4],["CH-2063","India","Facebook",1],["CH-2557","India","Walk-in",1],["CH-2526","Kathmandu Valley","Walk-in",2],["CH-2417","Kathmandu Valley","Booking Website",1],["CH-2118","India","Booking Website",2],["CH-2483","Kathmandu Valley","Phone",3],["CH-2010","Other International","Facebook",3],["CH-2311","Other Nepal","Facebook",4],["CH-2504","Kathmandu Valley","Booking Website",3],["CH-2608","India","Facebook",3],["CH-2275","Kathmandu Valley","Facebook",4],["CH-2282","Other International","Booking Website",2],["CH-2079","Kathmandu Valley","Facebook",1],["CH-2373","Kathmandu Valley","Phone",1],["CH-2547","Kathmandu Valley","Facebook",2],["CH-2014","Other International","Booking Website",3],["CH-2261","Kathmandu Valley","Facebook",2],["CH-2677","Kathmandu Valley","Phone",4],["CH-2284","Other International","Facebook",3],["CH-2330","Other Nepal","Facebook",2],["CH-2048","Kathmandu Valley","Phone",2],["CH-2471","Kathmandu Valley","Phone",1],["CH-2533","Other Nepal","Facebook",3],["CH-2611","India","Phone",4],["CH-2699","Other Nepal","Walk-in",5],["CH-2518","Other Nepal","Facebook",2],["CH-2126","Other Nepal","Facebook",1],["CH-2008","Kathmandu Valley","Phone",1],["CH-2676","Kathmandu Valley","Walk-in",3],["CH-2109","Other Nepal","Phone",1],["CH-2432","Other International","Phone",5],["CH-2164","Other Nepal","Booking Website",4],["CH-2093","Kathmandu Valley","Booking Website",3],["CH-2630","India","Facebook",3],["CH-2271","Other Nepal","Phone",2],["CH-2144","Other Nepal","Facebook",1],["CH-2682","Kathmandu Valley","Booking Website",2],["CH-2648","Kathmandu Valley","Facebook",1],["CH-2644","Other Nepal","Facebook",3],["CH-2645","India","Walk-in",3],["CH-2424","Kathmandu Valley","Facebook",2],["CH-2536","India","Phone",1],["CH-2462","Other Nepal","Booking Website",1],["CH-2568","Kathmandu Valley","Facebook",2],["CH-2143","Kathmandu Valley","Booking Website",1],["CH-2624","Kathmandu Valley","Booking Website",5],["CH-2362","Kathmandu Valley","Phone",3],["CH-2002","Kathmandu Valley","Walk-in",3],["CH-2358","Other Nepal","Booking Website",2],["CH-2684","Kathmandu Valley","Booking Website",2],["CH-2406","Kathmandu Valley","Facebook",2],["CH-2694","Kathmandu Valley","Booking Website",2],["CH-2458","Other International","Facebook",1],["CH-2541","Other Nepal","Facebook",4],["CH-2175","Kathmandu Valley","Phone",2],["CH-2135","Other Nepal","Walk-in",4],["CH-2220","Kathmandu Valley","Facebook",1],["CH-2267","India","Booking Website",2],["CH-2235","Kathmandu Valley","Phone",2],["CH-2161","Other International","Facebook",2],["CH-2249","Kathmandu Valley","Booking Website",3],["CH-2121","Kathmandu Valley","Booking Website",4],["CH-2100","Kathmandu Valley","Facebook",3],["CH-2446","Other International","Facebook",1],["CH-2445","India","Facebook",1],["CH-2318","Other International","Facebook",3],["CH-2232","India","Booking Website",1],["CH-2509","Kathmandu Valley","Phone",4],["CH-2359","Kathmandu Valley","Booking Website",3],["CH-2475","Kathmandu Valley","Facebook",1],["CH-2263","Kathmandu Valley","Phone",2],["CH-2361","India","Booking Website",1],["CH-2060","Kathmandu Valley","Phone",1],["CH-2534","India","Walk-in",1],["CH-2368","Kathmandu Valley","Walk-in",3],["CH-2219","Kathmandu Valley","Booking Website",1],["CH-2415","India","Facebook",3],["CH-2064","Kathmandu Valley","Facebook",3],["CH-2377","Other International","Booking Website",2],["CH-2634","Other Nepal","Facebook",3],["CH-2671","India","Phone",2],["CH-2589","Other Nepal","Facebook",1],["CH-2602","Other Nepal","Facebook",2],["CH-2123","Other Nepal","Booking Website",2],["CH-2212","Kathmandu Valley","Phone",1],["CH-2349","Other Nepal","Booking Website",1],["CH-2542","Kathmandu Valley","Phone",1],["CH-2588","Kathmandu Valley","Facebook",1],["CH-2228","Kathmandu Valley","Facebook",1],["CH-2355","Kathmandu Valley","Booking Website",1],["CH-2479","Kathmandu Valley","Walk-in",1],["CH-2519","Kathmandu Valley","Booking Website",3],["CH-2251","Kathmandu Valley","Facebook",1],["CH-2399","Other Nepal","Facebook",2],["CH-2489","Other Nepal","Walk-in",3],["CH-2659","Kathmandu Valley","Booking Website",2],["CH-2495","Kathmandu Valley","Facebook",3],["CH-2092","India","Facebook",2],["CH-2156","India","Booking Website",1],["CH-2146","Other International","Phone",2],["CH-2508","India","Walk-in",2],["CH-2074","Kathmandu Valley","Walk-in",1],["CH-2655","Kathmandu Valley","Phone",3],["CH-2299","Kathmandu Valley","Booking Website",2],["CH-2298","Kathmandu Valley","Facebook",1],["CH-2199","India","Phone",3],["CH-2438","Kathmandu Valley","Facebook",1],["CH-2179","Kathmandu Valley","Booking Website",1],["CH-2034","Kathmandu Valley","Phone",2],["CH-2086","Kathmandu Valley","Phone",1],["CH-2433","India","Phone",1],["CH-2281","Other Nepal","Walk-in",1],["CH-2582","Kathmandu Valley","Walk-in",2],["CH-2493","Kathmandu Valley","Facebook",2],["CH-2680","Kathmandu Valley","Facebook",3],["CH-2663","Kathmandu Valley","Phone",5],["CH-2106","India","Walk-in",2],["CH-2042","Kathmandu Valley","Walk-in",3],["CH-2612","Other Nepal","Facebook",2],["CH-2442","Other Nepal","Facebook",1],["CH-2524","India","Phone",1],["CH-2264","Other International","Facebook",1],["CH-2418","Kathmandu Valley","Walk-in",2],["CH-2637","Kathmandu Valley","Facebook",3],["CH-2133","Kathmandu Valley","Facebook",4],["CH-2331","Other International","Facebook",2],["CH-2105","India","Phone",2],["CH-2072","Kathmandu Valley","Phone",6],["CH-2376","Kathmandu Valley","Facebook",1],["CH-2218","Other International","Booking Website",1],["CH-2419","India","Facebook",3],["CH-2257","India","Facebook",2],["CH-2460","India","Walk-in",1],["CH-2188","Other Nepal","Facebook",3],["CH-2431","Other International","Phone",2],["CH-2172","Kathmandu Valley","Phone",2],["CH-2037","Kathmandu Valley","Phone",2],["CH-2336","Kathmandu Valley","Walk-in",2],["CH-2183","Kathmandu Valley","Booking Website",1],["CH-2695","Kathmandu Valley","Facebook",2],["CH-2450","Kathmandu Valley","Facebook",1],["CH-2016","Other Nepal","Facebook",1],["CH-2240","Kathmandu Valley","Phone",1],["CH-2481","Other International","Facebook",3],["CH-2609","Kathmandu Valley","Booking Website",3],["CH-2405","Kathmandu Valley","Phone",1],["CH-2247","Kathmandu Valley","Booking Website",2],["CH-2501","Kathmandu Valley","Walk-in",5],["CH-2070","Kathmandu Valley","Phone",2],["CH-2573","Other Nepal","Facebook",1],["CH-2603","Other Nepal","Booking Website",1],["CH-2583","Kathmandu Valley","Phone",1],["CH-2087","Other Nepal","Phone",3],["CH-2050","Kathmandu Valley","Booking Website",2],["CH-2480","Kathmandu Valley","Phone",3],["CH-2091","Kathmandu Valley","Phone",2],["CH-2277","Kathmandu Valley","Facebook",4],["CH-2398","Kathmandu Valley","Phone",1],["CH-2378","Other International","Walk-in",2],["CH-2157","Kathmandu Valley","Facebook",4],["CH-2279","Kathmandu Valley","Walk-in",3],["CH-2477","Other Nepal","Facebook",2],["CH-2622","Kathmandu Valley","Phone",3],["CH-2388","Kathmandu Valley","Phone",2],["CH-2466","Kathmandu Valley","Facebook",1],["CH-2451","Kathmandu Valley","Facebook",2],["CH-2006","Kathmandu Valley","Phone",3],["CH-2544","Kathmandu Valley","Facebook",2],["CH-2428","Kathmandu Valley","Walk-in",1],["CH-2497","Kathmandu Valley","Phone",3],["CH-2022","Kathmandu Valley","Facebook",1],["CH-2152","Kathmandu Valley","Facebook",1],["CH-2038","Kathmandu Valley","Facebook",2],["CH-2238","Kathmandu Valley","Booking Website",2],["CH-2457","Kathmandu Valley","Facebook",1],["CH-2338","Other Nepal","Phone",2],["CH-2521","Other International","Booking Website",2],["CH-2204","Other International","Phone",1],["CH-2018","Kathmandu Valley","Facebook",2],["CH-2147","Kathmandu Valley","Booking Website",2],["CH-2661","Other Nepal","Phone",2],["CH-2618","Kathmandu Valley","Phone",3],["CH-2393","Other Nepal","Facebook",2],["CH-2288","Kathmandu Valley","Facebook",4],["CH-2176","Kathmandu Valley","Phone",1],["CH-2606","India","Walk-in",2],["CH-2301","India","Walk-in",1],["CH-2170","Kathmandu Valley","Facebook",3],["CH-2595","Kathmandu Valley","Facebook",2],["CH-2426","Kathmandu Valley","Phone",2],["CH-2633","Kathmandu Valley","Facebook",3],["CH-2604","Kathmandu Valley","Phone",1],["CH-2473","Other International","Phone",3],["CH-2345","Kathmandu Valley","Phone",3],["CH-2391","Other Nepal","Facebook",3],["CH-2385","Kathmandu Valley","Walk-in",2],["CH-2339","Kathmandu Valley","Facebook",3],["CH-2303","India","Facebook",1],["CH-2597","Kathmandu Valley","Phone",2],["CH-2420","Kathmandu Valley","Booking Website",2],["CH-2615","Kathmandu Valley","Facebook",3],["CH-2614","Kathmandu Valley","Facebook",1],["CH-2003","Other Nepal","Walk-in",2],["CH-2528","Kathmandu Valley","Walk-in",2],["CH-2033","Kathmandu Valley","Phone",3],["CH-2592","Kathmandu Valley","Booking Website",2],["CH-2335","Kathmandu Valley","Facebook",3],["CH-2096","Kathmandu Valley","Facebook",2],["CH-2629","Kathmandu Valley","Facebook",1],["CH-2233","Kathmandu Valley","Facebook",2],["CH-2221","Other Nepal","Facebook",2],["CH-2241","Kathmandu Valley","Facebook",2],["CH-2616","Kathmandu Valley","Facebook",1],["CH-2510","Other Nepal","Phone",1],["CH-2021","Kathmandu Valley","Facebook",1],["CH-2142","Kathmandu Valley","Facebook",3],["CH-2276","Kathmandu Valley","Booking Website",1],["CH-2367","Kathmandu Valley","Facebook",3],["CH-2472","Kathmandu Valley","Phone",1],["CH-2513","Kathmandu Valley","Phone",2],["CH-2350","Kathmandu Valley","Phone",3],["CH-2593","Kathmandu Valley","Facebook",1],["CH-2423","Kathmandu Valley","Walk-in",2],["CH-2293","India","Booking Website",3],["CH-2613","Other Nepal","Phone",1],["CH-2113","Kathmandu Valley","Facebook",4],["CH-2642","India","Phone",1],["CH-2561","Kathmandu Valley","Phone",3],["CH-2494","Other Nepal","Phone",1],["CH-2427","Other Nepal","Facebook",1],["CH-2024","India","Phone",1],["CH-2163","Kathmandu Valley","Facebook",3],["CH-2036","Kathmandu Valley","Booking Website",1],["CH-2186","Other Nepal","Facebook",2],["CH-2039","Kathmandu Valley","Phone",1],["CH-2647","India","Facebook",2],["CH-2104","Kathmandu Valley","Facebook",2],["CH-2030","Other Nepal","Facebook",3],["CH-2587","India","Walk-in",1],["CH-2454","Kathmandu Valley","Phone",1],["CH-2011","Kathmandu Valley","Booking Website",1],["CH-2516","India","Booking Website",2],["CH-2425","Other Nepal","Facebook",3],["CH-2636","Kathmandu Valley","Facebook",2],["CH-2053","India","Walk-in",2],["CH-2667","Kathmandu Valley","Phone",3],["CH-2200","Other Nepal","Facebook",1],["CH-2237","Other Nepal","Facebook",2],["CH-2124","Kathmandu Valley","Walk-in",3],["CH-2332","India","Facebook",2],["CH-2081","Other Nepal","Facebook",1],["CH-2207","Other Nepal","Phone",2],["CH-2546","Kathmandu Valley","Facebook",2],["CH-2265","Other Nepal","Walk-in",3],["CH-2474","Other Nepal","Phone",2],["CH-2328","Other Nepal","Phone",3],["CH-2619","Other Nepal","Booking Website",2],["CH-2245","Other International","Phone",3],["CH-2555","Other Nepal","Walk-in",1],["CH-2046","Kathmandu Valley","Phone",1],["CH-2402","India","Booking Website",6],["CH-2103","Other Nepal","Phone",1],["CH-2023","Other Nepal","Phone",3],["CH-2687","Kathmandu Valley","Facebook",1],["CH-2370","Other Nepal","Walk-in",1],["CH-2190","Kathmandu Valley","Facebook",1],["CH-2414","Kathmandu Valley","Booking Website",2],["CH-2678","Kathmandu Valley","Phone",4],["CH-2400","Kathmandu Valley","Facebook",2],["CH-2054","India","Walk-in",2],["CH-2155","Kathmandu Valley","Facebook",1],["CH-2641","Kathmandu Valley","Facebook",1],["CH-2356","Kathmandu Valley","Facebook",6],["CH-2216","Kathmandu Valley","Phone",4],["CH-2506","India","Walk-in",2],["CH-2529","Kathmandu Valley","Booking Website",4],["CH-2278","Kathmandu Valley","Booking Website",3],["CH-2411","Other International","Phone",2],["CH-2044","Kathmandu Valley","Walk-in",2],["CH-2560","Other Nepal","Phone",2],["CH-2656","Kathmandu Valley","Walk-in",2],["CH-2341","India","Phone",2],["CH-2297","Kathmandu Valley","Walk-in",2],["CH-2119","India","Facebook",1],["CH-2394","Kathmandu Valley","Phone",3],["CH-2422","Other Nepal","Phone",5],["CH-2564","Kathmandu Valley","Phone",4],["CH-2482","India","Facebook",2],["CH-2173","Other Nepal","Facebook",2],["CH-2409","Kathmandu Valley","Phone",2],["CH-2165","Kathmandu Valley","Booking Website",4],["CH-2180","Kathmandu Valley","Phone",3],["CH-2383","Kathmandu Valley","Facebook",2],["CH-2566","Other International","Facebook",1],["CH-2101","Other Nepal","Phone",1],["CH-2167","Other International","Booking Website",2],["CH-2309","Kathmandu Valley","Booking Website",1],["CH-2660","Kathmandu Valley","Walk-in",3],["CH-2421","Kathmandu Valley","Booking Website",2],["CH-2465","Kathmandu Valley","Booking Website",3],["CH-2197","Kathmandu Valley","Phone",2],["CH-2664","Kathmandu Valley","Phone",1],["CH-2369","Kathmandu Valley","Phone",2],["CH-2071","Kathmandu Valley","Walk-in",2],["CH-2102","Kathmandu Valley","Phone",4],["CH-2698","Kathmandu Valley","Phone",1],["CH-2662","India","Phone",2],["CH-2346","Kathmandu Valley","Walk-in",3],["CH-2134","Kathmandu Valley","Walk-in",1],["CH-2640","Other Nepal","Booking Website",3],["CH-2069","Other International","Phone",2],["CH-2191","Other International","Booking Website",1],["CH-2575","Kathmandu Valley","Phone",2],["CH-2379","Kathmandu Valley","Phone",6],["CH-2448","Kathmandu Valley","Walk-in",3],["CH-2412","Kathmandu Valley","Booking Website",3]],"hovertemplate":"Room type=Standard\u003cbr\u003ePrice per night (NPR)=%{x}\u003cbr\u003eGuest rating (1\u20135)=%{y}\u003cbr\u003eguests=%{marker.size}\u003cbr\u003ebooking_id=%{customdata[0]}\u003cbr\u003eguest_origin=%{customdata[1]}\u003cbr\u003ebooking_channel=%{customdata[2]}\u003cbr\u003enights=%{customdata[3]}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Standard","marker":{"color":"#636efa","size":{"dtype":"i1","bdata":"AQIBAgIDAwECAgEBAwICAwIBAwECAwMDAQECAwECAgEDAwMCAQIDAwEBAgIDAgICAwMDAwIBAQIBAQMDAQICAQIDAQEBAwMBAQIBAQEBAgMBAwECAQEBAwIBAwICAwECAQIDAgIDAgMDAwEBAgMDAQIDAgMDAgIBAwECAQMBAwICAQIDAwMDAQICAQICAQMDAQMBAwMCAwMCAgIBAQICAgECAgIBAgMBAwMCAwIDAgMCAQMCAQEDAwMBAQIBAgICAQMDAgMBAgIBAgECAgECAQECAgECAgEDAQEDAwMCAQMDAQIBAwMCAQICAQIBAgECAQIBAwMBAQMCAwMCAgEBAQEBAQECAwIBAQICAgIDAwMDAQMDAgEBAgIDAQEDAwIDAQMCAwEDAQEDAwIBAQMDAwECAgEBAwICAwEDAgMBAQMCAgMCAgMDAQICAQECAQMCAgMDAQECAQECAgEDAQECAwEBAwMCAQIB"},"sizemode":"area","sizeref":0.015,"symbol":"circle"},"mode":"markers","name":"Standard","orientation":"v","showlegend":true,"x":{"dtype":"f8","bdata":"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"},"xaxis":"x","y":{"dtype":"f8","bdata":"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\u002fMzMzMzMzE0AAAAAAAAAQQAAAAAAAAPh\u002fzczMzMzMEkDNzMzMzMwQQAAAAAAAABBAZmZmZmZmDkCamZmZmZkTQM3MzMzMzAxAAAAAAAAAEkDNzMzMzMwSQM3MzMzMzBBAmpmZmZmZEUCamZmZmZkRQJqZmZmZmRFAAAAAAAAAEkAAAAAAAAAQQDMzMzMzMxNAMzMzMzMzEUDNzMzMzMwQQAAAAAAAABBAZmZmZmZmEEDNzMzMzMwQQAAAAAAAABRAmpmZmZmZEUCamZmZmZkTQDMzMzMzMxNAZmZmZmZmEEDNzMzMzMwQQDMzMzMzMxFAzczMzMzMEEAzMzMzMzMRQAAAAAAAABJAAAAAAAAAFEAAAAAAAAAMQM3MzMzMzBJAzczMzMzMEEAzMzMzMzMTQGZmZmZmZhJAMzMzMzMzD0DNzMzMzMwMQDMzMzMzMwtAmpmZmZmZCUAAAAAAAAASQGZmZmZmZhJAmpmZmZmZEUAAAAAAAAAQQAAAAAAAAPh\u002fAAAAAAAAFEBmZmZmZmYOQGZmZmZmZg5AMzMzMzMzC0CamZmZmZkNQDMzMzMzMwtAzczMzMzMEECamZmZmZkNQGZmZmZmZg5AMzMzMzMzD0AAAAAAAAAQQJqZmZmZmRFAMzMzMzMzC0AzMzMzMzMRQAAAAAAAABJAZmZmZmZmEEBmZmZmZmYOQAAAAAAAABBAAAAAAAAAEEAAAAAAAAAQQAAAAAAAABRAMzMzMzMzE0AzMzMzMzMLQM3MzMzMzBJAzczMzMzMEEDNzMzMzMwSQAAAAAAAAAhAzczMzMzMEECamZmZmZkNQGZmZmZmZhBAMzMzMzMzD0BmZmZmZmYSQAAAAAAAABRAmpmZmZmZDUAzMzMzMzMPQGZmZmZmZg5AMzMzMzMzD0AzMzMzMzMRQGZmZmZmZhBAZmZmZmZmEkAzMzMzMzMPQDMzMzMzMxFAAAAAAAAAEEBmZmZmZmYSQAAAAAAAABJAZmZmZmZmDkBmZmZmZmYSQGZmZmZmZgpA"},"yaxis":"y","type":"scatter"},{"customdata":[["CH-2577","Other Nepal","Booking Website",3],["CH-2679","India","Walk-in",2],["CH-2674","Other Nepal","Walk-in",2],["CH-2413","Kathmandu Valley","Facebook",3],["CH-2049","Kathmandu Valley","Phone",2],["CH-2252","Kathmandu Valley","Walk-in",1],["CH-2181","India","Phone",3],["CH-2436","Other Nepal","Facebook",3],["CH-2625","Other International","Walk-in",4],["CH-2028","Kathmandu Valley","Phone",4],["CH-2274","Other Nepal","Facebook",3],["CH-2136","Kathmandu Valley","Booking Website",3],["CH-2320","Other Nepal","Facebook",2],["CH-2681","Other Nepal","Booking Website",1],["CH-2025","Other Nepal","Phone",4],["CH-2308","India","Facebook",2],["CH-2012","Kathmandu Valley","Facebook",3],["CH-2344","Kathmandu Valley","Phone",2],["CH-2364","Other Nepal","Booking Website",2],["CH-2304","Kathmandu Valley","Facebook",2],["CH-2295","Kathmandu Valley","Facebook",2],["CH-2148","Kathmandu Valley","Facebook",1],["CH-2520","India","Phone",3],["CH-2455","India","Facebook",2],["CH-2205","Kathmandu Valley","Facebook",4],["CH-2354","Other Nepal","Facebook",2],["CH-2075","Kathmandu Valley","Facebook",4],["CH-2242","Kathmandu Valley","Booking Website",2],["CH-2107","India","Phone",3],["CH-2569","Other International","Booking Website",2],["CH-2000","Other Nepal","Facebook",3],["CH-2397","Kathmandu Valley","Facebook",1],["CH-2129","Other Nepal","Phone",1],["CH-2631","India","Phone",1],["CH-2556","Kathmandu Valley","Booking Website",2],["CH-2224","Other International","Facebook",3],["CH-2211","Kathmandu Valley","Facebook",2],["CH-2062","Other International","Facebook",2],["CH-2151","Other Nepal","Facebook",2],["CH-2319","Kathmandu Valley","Booking Website",1],["CH-2097","Kathmandu Valley","Booking Website",1],["CH-2065","India","Facebook",3],["CH-2410","India","Phone",5],["CH-2543","Kathmandu Valley","Phone",2],["CH-2464","India","Phone",4],["CH-2365","India","Facebook",4],["CH-2389","Other International","Facebook",3],["CH-2231","Other Nepal","Facebook",1],["CH-2269","India","Facebook",1],["CH-2550","Kathmandu Valley","Facebook",2],["CH-2149","Kathmandu Valley","Facebook",1],["CH-2150","Kathmandu Valley","Walk-in",2],["CH-2617","Other International","Phone",5],["CH-2243","Kathmandu Valley","Phone",5],["CH-2027","Other Nepal","Phone",1],["CH-2077","Kathmandu Valley","Phone",1],["CH-2125","Kathmandu Valley","Walk-in",1],["CH-2052","Other Nepal","Facebook",3],["CH-2693","Kathmandu Valley","Walk-in",4],["CH-2085","Kathmandu Valley","Phone",2],["CH-2363","Other Nepal","Facebook",2],["CH-2484","Other International","Booking Website",4],["CH-2578","Kathmandu Valley","Facebook",2],["CH-2193","Kathmandu Valley","Facebook",1],["CH-2574","Kathmandu Valley","Booking Website",2],["CH-2208","Kathmandu Valley","Facebook",2],["CH-2116","Other International","Facebook",2],["CH-2552","India","Facebook",3],["CH-2313","Kathmandu Valley","Facebook",3],["CH-2291","Kathmandu Valley","Booking Website",2],["CH-2283","Kathmandu Valley","Phone",5],["CH-2638","Kathmandu Valley","Booking Website",1],["CH-2202","Other International","Facebook",1],["CH-2545","Other International","Phone",1],["CH-2580","Kathmandu Valley","Facebook",2],["CH-2209","Other Nepal","Walk-in",1],["CH-2658","Kathmandu Valley","Facebook",2],["CH-2217","Kathmandu Valley","Facebook",1],["CH-2266","Other International","Phone",4],["CH-2439","Kathmandu Valley","Phone",2],["CH-2182","Kathmandu Valley","Walk-in",4],["CH-2486","Other Nepal","Phone",4],["CH-2201","Kathmandu Valley","Facebook",3],["CH-2570","Kathmandu Valley","Booking Website",2],["CH-2061","Kathmandu Valley","Booking Website",2],["CH-2122","Kathmandu Valley","Phone",2],["CH-2340","Kathmandu Valley","Facebook",4],["CH-2185","Other International","Phone",1],["CH-2507","India","Booking Website",1],["CH-2453","Other International","Facebook",3],["CH-2429","India","Facebook",2],["CH-2599","Kathmandu Valley","Facebook",1],["CH-2590","Other Nepal","Phone",3],["CH-2598","Kathmandu Valley","Facebook",2],["CH-2259","Other Nepal","Booking Website",2],["CH-2090","Kathmandu Valley","Phone",2],["CH-2017","Kathmandu Valley","Facebook",3],["CH-2287","Kathmandu Valley","Booking Website",2],["CH-2456","Kathmandu Valley","Facebook",5],["CH-2013","Other Nepal","Booking Website",3],["CH-2434","Kathmandu Valley","Facebook",3],["CH-2539","Other Nepal","Phone",2],["CH-2469","Other International","Facebook",4],["CH-2584","Kathmandu Valley","Facebook",2],["CH-2532","India","Phone",1],["CH-2019","Kathmandu Valley","Walk-in",3],["CH-2443","Other International","Walk-in",4],["CH-2372","Kathmandu Valley","Booking Website",3],["CH-2537","India","Facebook",5],["CH-2403","Kathmandu Valley","Phone",2],["CH-2289","Kathmandu Valley","Booking Website",2],["CH-2665","India","Phone",1],["CH-2154","Kathmandu Valley","Phone",3],["CH-2515","Other Nepal","Phone",1],["CH-2139","Kathmandu Valley","Walk-in",3],["CH-2416","Kathmandu Valley","Booking Website",2],["CH-2670","Kathmandu Valley","Walk-in",1],["CH-2505","Other Nepal","Walk-in",3],["CH-2396","Other Nepal","Booking Website",2],["CH-2649","Other Nepal","Facebook",1],["CH-2549","Kathmandu Valley","Facebook",3],["CH-2210","Kathmandu Valley","Phone",5],["CH-2229","Kathmandu Valley","Walk-in",2],["CH-2430","Other International","Booking Website",1],["CH-2500","Kathmandu Valley","Facebook",5],["CH-2045","Kathmandu Valley","Booking Website",1],["CH-2171","Other International","Phone",2],["CH-2352","Kathmandu Valley","Phone",3],["CH-2530","Kathmandu Valley","Booking Website",3],["CH-2268","India","Facebook",1],["CH-2610","India","Facebook",4],["CH-2290","Kathmandu Valley","Booking Website",5],["CH-2386","Other International","Facebook",2],["CH-2130","Kathmandu Valley","Phone",4],["CH-2292","India","Walk-in",5],["CH-2323","Kathmandu Valley","Phone",3],["CH-2572","Other Nepal","Phone",1],["CH-2032","Kathmandu Valley","Phone",2],["CH-2203","Kathmandu Valley","Phone",1],["CH-2226","India","Facebook",3],["CH-2527","Other International","Booking Website",4],["CH-2635","Kathmandu Valley","Booking Website",4],["CH-2600","Other International","Phone",1],["CH-2525","Kathmandu Valley","Walk-in",1],["CH-2596","Kathmandu Valley","Phone",2],["CH-2166","Kathmandu Valley","Booking Website",1],["CH-2312","Kathmandu Valley","Phone",3],["CH-2225","Kathmandu Valley","Booking Website",2],["CH-2347","Other International","Facebook",2],["CH-2112","Other Nepal","Phone",4],["CH-2159","Kathmandu Valley","Booking Website",3],["CH-2390","India","Facebook",2],["CH-2452","Other International","Facebook",3],["CH-2222","India","Phone",4],["CH-2688","Other International","Booking Website",1],["CH-2273","Other Nepal","Walk-in",1],["CH-2196","Kathmandu Valley","Facebook",1],["CH-2248","Other Nepal","Facebook",3],["CH-2114","Kathmandu Valley","Phone",2],["CH-2463","Kathmandu Valley","Facebook",2],["CH-2632","Kathmandu Valley","Phone",2],["CH-2321","Other Nepal","Facebook",2],["CH-2395","Kathmandu Valley","Facebook",3],["CH-2585","Other Nepal","Facebook",2],["CH-2258","Other Nepal","Facebook",3],["CH-2333","Other Nepal","Booking Website",2],["CH-2491","India","Facebook",3],["CH-2255","Other Nepal","Phone",1],["CH-2140","Other International","Facebook",3],["CH-2127","Other Nepal","Booking Website",1],["CH-2314","India","Facebook",4],["CH-2004","Kathmandu Valley","Facebook",2],["CH-2117","India","Booking Website",1],["CH-2315","Kathmandu Valley","Booking Website",1],["CH-2162","Kathmandu Valley","Phone",2],["CH-2015","India","Phone",3],["CH-2490","Kathmandu Valley","Phone",3],["CH-2571","Other Nepal","Phone",2],["CH-2654","Kathmandu Valley","Facebook",2],["CH-2650","Other Nepal","Booking Website",3],["CH-2141","Other International","Phone",2],["CH-2666","Kathmandu Valley","Booking Website",2],["CH-2371","India","Walk-in",1],["CH-2300","Other International","Walk-in",3],["CH-2511","India","Phone",2],["CH-2437","Kathmandu Valley","Phone",6],["CH-2056","Kathmandu Valley","Phone",3],["CH-2327","India","Booking Website",1]],"hovertemplate":"Room type=Deluxe\u003cbr\u003ePrice per night (NPR)=%{x}\u003cbr\u003eGuest rating (1\u20135)=%{y}\u003cbr\u003eguests=%{marker.size}\u003cbr\u003ebooking_id=%{customdata[0]}\u003cbr\u003eguest_origin=%{customdata[1]}\u003cbr\u003ebooking_channel=%{customdata[2]}\u003cbr\u003enights=%{customdata[3]}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Deluxe","marker":{"color":"#EF553B","size":{"dtype":"i1","bdata":"AgMBAgEDAgMBAwIDAQIBAgIDAgEBAQECAwMBAwIDAwIBAgEDAwIDAgIBAwECAwMDAQEDAwMBAwMDAQMBAgICAgEBAgICAwIDAQIDAQMDAgIBAQEBAgEDAQEDAgMBAgIDAwICAgECAQMCAgIBAwMCAgIBAgMDAwIDAwMDAgICAgIBAwEBAQMBAwEBAQMDAgIDAQICAgMCAwIBAQIBAgEBAwIBAgECAgMCAwEBAQMBAgMCAQEBAgEDAwIBAgE="},"sizemode":"area","sizeref":0.015,"symbol":"circle"},"mode":"markers","name":"Deluxe","orientation":"v","showlegend":true,"x":{"dtype":"f8","bdata":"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"},"xaxis":"x","y":{"dtype":"f8","bdata":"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"},"yaxis":"y","type":"scatter"},{"customdata":[["CH-2132","Kathmandu Valley","Facebook",3],["CH-2375","India","Booking Website",3],["CH-2310","Kathmandu Valley","Booking Website",3],["CH-2099","Kathmandu Valley","Phone",2],["CH-2307","Other International","Walk-in",3],["CH-2381","Other Nepal","Phone",1],["CH-2066","Kathmandu Valley","Phone",1],["CH-2567","Kathmandu Valley","Facebook",1],["CH-2348","Kathmandu Valley","Facebook",3],["CH-2206","Kathmandu Valley","Phone",2],["CH-2329","Kathmandu Valley","Booking Website",4],["CH-2080","India","Facebook",1],["CH-2059","Kathmandu Valley","Booking Website",3],["CH-2058","Kathmandu Valley","Facebook",1],["CH-2078","Kathmandu Valley","Walk-in",2],["CH-2041","Other Nepal","Facebook",3],["CH-2337","Kathmandu Valley","Facebook",1],["CH-2067","Kathmandu Valley","Walk-in",1],["CH-2262","Kathmandu Valley","Walk-in",3],["CH-2488","Kathmandu Valley","Facebook",1],["CH-2227","Other Nepal","Phone",1],["CH-2562","Kathmandu Valley","Phone",2],["CH-2035","India","Booking Website",1],["CH-2485","Other International","Facebook",2],["CH-2357","Other Nepal","Facebook",2],["CH-2470","Kathmandu Valley","Booking Website",1],["CH-2215","Other International","Phone",2],["CH-2467","Other Nepal","Facebook",4],["CH-2646","Kathmandu Valley","Booking Website",4],["CH-2447","Kathmandu Valley","Phone",2],["CH-2686","Kathmandu Valley","Booking Website",5],["CH-2334","Other International","Booking Website",2],["CH-2178","Kathmandu Valley","Walk-in",4],["CH-2088","Kathmandu Valley","Walk-in",2],["CH-2316","India","Facebook",1],["CH-2551","Other Nepal","Facebook",5],["CH-2322","Kathmandu Valley","Phone",1],["CH-2272","India","Phone",1],["CH-2408","Kathmandu Valley","Booking Website",1],["CH-2246","Other Nepal","Phone",1],["CH-2692","Kathmandu Valley","Phone",1],["CH-2382","India","Facebook",6],["CH-2461","India","Facebook",1],["CH-2324","Kathmandu Valley","Phone",1],["CH-2351","Kathmandu Valley","Phone",3],["CH-2468","Kathmandu Valley","Booking Website",2],["CH-2317","Kathmandu Valley","Booking Website",1],["CH-2496","Other International","Walk-in",1],["CH-2651","Other Nepal","Facebook",3],["CH-2502","Kathmandu Valley","Walk-in",4],["CH-2256","Kathmandu Valley","Facebook",2],["CH-2558","Kathmandu Valley","Phone",4],["CH-2675","India","Walk-in",2],["CH-2108","Kathmandu Valley","Facebook",2],["CH-2260","India","Booking Website",4],["CH-2057","India","Facebook",5],["CH-2145","Kathmandu Valley","Booking Website",2],["CH-2591","Kathmandu Valley","Phone",3],["CH-2250","Kathmandu Valley","Phone",1],["CH-2605","India","Phone",1],["CH-2214","India","Facebook",2],["CH-2673","India","Facebook",3],["CH-2565","Kathmandu Valley","Facebook",3],["CH-2306","Kathmandu Valley","Facebook",2],["CH-2302","India","Facebook",1],["CH-2236","Kathmandu Valley","Walk-in",4],["CH-2487","Kathmandu Valley","Facebook",4],["CH-2001","Kathmandu Valley","Booking Website",1],["CH-2082","Kathmandu Valley","Phone",4],["CH-2076","Kathmandu Valley","Facebook",2],["CH-2366","Other International","Walk-in",1],["CH-2672","Other Nepal","Walk-in",3],["CH-2374","Kathmandu Valley","Facebook",2],["CH-2576","Kathmandu Valley","Booking Website",3],["CH-2407","India","Walk-in",3],["CH-2360","India","Booking Website",1],["CH-2184","Other Nepal","Facebook",2],["CH-2073","Kathmandu Valley","Walk-in",3],["CH-2286","Kathmandu Valley","Phone",2],["CH-2657","Kathmandu Valley","Phone",2],["CH-2384","Other Nepal","Phone",2],["CH-2540","Other International","Facebook",4],["CH-2192","Other International","Phone",2],["CH-2342","India","Booking Website",1],["CH-2435","Kathmandu Valley","Phone",6],["CH-2187","Kathmandu Valley","Facebook",3],["CH-2020","Kathmandu Valley","Walk-in",3],["CH-2158","Kathmandu Valley","Phone",5],["CH-2553","Kathmandu Valley","Facebook",2],["CH-2523","India","Phone",2],["CH-2254","Kathmandu Valley","Facebook",2],["CH-2441","Kathmandu Valley","Booking Website",3],["CH-2068","Kathmandu Valley","Facebook",1],["CH-2305","Other Nepal","Phone",2],["CH-2440","Kathmandu Valley","Facebook",1],["CH-2353","Kathmandu Valley","Walk-in",2],["CH-2689","Other Nepal","Walk-in",5],["CH-2084","Other Nepal","Facebook",2],["CH-2512","Kathmandu Valley","Phone",1],["CH-2110","Other International","Booking Website",1],["CH-2683","Other Nepal","Phone",3],["CH-2517","Kathmandu Valley","Facebook",2],["CH-2449","India","Facebook",2],["CH-2055","India","Walk-in",5],["CH-2244","India","Phone",3],["CH-2098","India","Facebook",1],["CH-2559","Other Nepal","Booking Website",1],["CH-2685","Kathmandu Valley","Walk-in",3],["CH-2669","Kathmandu Valley","Booking Website",3],["CH-2120","India","Walk-in",3],["CH-2128","Kathmandu Valley","Walk-in",1],["CH-2198","India","Facebook",1],["CH-2177","Kathmandu Valley","Facebook",1],["CH-2623","Other International","Facebook",3],["CH-2696","Other Nepal","Facebook",2],["CH-2160","Kathmandu Valley","Walk-in",2],["CH-2174","Other International","Walk-in",1],["CH-2535","Other Nepal","Facebook",4],["CH-2652","Other International","Phone",2],["CH-2325","Other International","Phone",1],["CH-2538","Kathmandu Valley","Booking Website",1],["CH-2380","Other Nepal","Booking Website",3],["CH-2115","Kathmandu Valley","Facebook",3],["CH-2083","Kathmandu Valley","Walk-in",4],["CH-2498","Kathmandu Valley","Facebook",4],["CH-2270","Kathmandu Valley","Phone",2],["CH-2554","Other International","Facebook",3],["CH-2195","Kathmandu Valley","Walk-in",4],["CH-2239","India","Booking Website",2],["CH-2563","Kathmandu Valley","Facebook",1],["CH-2514","Kathmandu Valley","Walk-in",3],["CH-2285","Kathmandu Valley","Facebook",1],["CH-2586","Kathmandu Valley","Facebook",3],["CH-2639","India","Booking Website",1],["CH-2029","Other Nepal","Walk-in",4],["CH-2153","India","Booking Website",2],["CH-2223","India","Booking Website",2],["CH-2253","Kathmandu Valley","Phone",2],["CH-2137","Kathmandu Valley","Phone",2],["CH-2051","Kathmandu Valley","Phone",2],["CH-2326","Kathmandu Valley","Facebook",4],["CH-2444","Kathmandu Valley","Facebook",3],["CH-2007","Other Nepal","Booking Website",2],["CH-2005","Kathmandu Valley","Walk-in",3],["CH-2503","Kathmandu Valley","Phone",2],["CH-2621","Kathmandu Valley","Phone",2],["CH-2189","Kathmandu Valley","Phone",2],["CH-2280","Kathmandu Valley","Booking Website",1],["CH-2111","Kathmandu Valley","Booking Website",1],["CH-2531","Other International","Facebook",2],["CH-2169","Other Nepal","Phone",2],["CH-2294","Kathmandu Valley","Walk-in",1]],"hovertemplate":"Room type=Family Cottage\u003cbr\u003ePrice per night (NPR)=%{x}\u003cbr\u003eGuest rating (1\u20135)=%{y}\u003cbr\u003eguests=%{marker.size}\u003cbr\u003ebooking_id=%{customdata[0]}\u003cbr\u003eguest_origin=%{customdata[1]}\u003cbr\u003ebooking_channel=%{customdata[2]}\u003cbr\u003enights=%{customdata[3]}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Family Cottage","marker":{"color":"#00cc96","size":{"dtype":"i1","bdata":"BAYGAwYFBAMEAwQGBQMFBQUGBgQGBQYFAwYGBQMDBQQFBQMGAwUFBgMFAwQDBAQEAwMGBAUEBAYEAwYFBgYGBQUEAwMDAwYDAwUGBQQEAwUGBgUEAwMDBQMDAwQFBAQGAwYGBQYFAwUGBgQGBgUEAwYFBQQEBAYGAwQEAwQEBQQGBAMFBQUDBAQFAwYEBQQEAwMEBQMDBgU="},"sizemode":"area","sizeref":0.015,"symbol":"circle"},"mode":"markers","name":"Family Cottage","orientation":"v","showlegend":true,"x":{"dtype":"f8","bdata":"AAAAAAAUuUAAAAAAANS3QAAAAAAAfrhAAAAAAAC6uEAAAAAAAPy3QAAAAAAAhrVAAAAAAAAQuEAAAAAAAAC5QAAAAAAANLdAAAAAAAAgt0AAAAAAAOK4QAAAAAAA4LVAAAAAAAC2t0AAAAAAAMa2QAAAAAAAOrZAAAAAAAB2tkAAAAAAAOy4QAAAAAAAfrhAAAAAAAAEtUAAAAAAAC64QAAAAAAAxrZAAAAAAAA6tkAAAAAAAOK4QAAAAAAABrhAAAAAAAActkAAAAAAAAy3QAAAAAAA2L1AAAAAAAC6uEAAAAAAAD68QAAAAAAAQL9AAAAAAACqvkAAAAAAAKq+QAAAAAAAEL1AAAAAAAAEv0AAAAAAALC9QAAAAAAAKrxAAAAAAAB0vUAAAAAAABPAQAAAAAAA5r5AAAAAAAAuvUAAAAAAAKC+QAAAAAAA5LtAAAAAAABUwEAAAAAAAO67QAAAAAAAar1AAAAAAADsvUAAAAAAAKS6QAAAAAAAwLxAAAAAAAAsv0AAAAAAALi1QAAAAAAASLxAAAAAAAAouUAAAAAAAAK3QAAAAAAAZrdAAAAAAAD6uUAAAAAAAFa4QAAAAAAAjrdAAAAAAABMuEAAAAAAAKS1QAAAAAAAlrlAAAAAAACQtUAAAAAAANS3QAAAAAAAnLhAAAAAAADutkAAAAAAADq2QAAAAAAAXLdAAAAAAAAkuEAAAAAAANq2QAAAAAAAZrdAAAAAAAA0t0AAAAAAAMa2QAAAAAAARLZAAAAAAADgtUAAAAAAADS3QAAAAAAADLdAAAAAAAAgt0AAAAAAAOq1QAAAAAAAHrlAAAAAAADsuEAAAAAAALa3QAAAAAAAarhAAAAAAAC6uEAAAAAAAEi3QAAAAAAA\u002fLdAAAAAAAAauEAAAAAAAIS3QAAAAAAALrhAAAAAAAAkuEAAAAAAAJy4QAAAAAAAtrdAAAAAAADctEAAAAAAAPq5QAAAAAAAZLlAAAAAAADatkAAAAAAABS5QAAAAAAAqrlAAAAAAACKtkAAAAAAAEq6QAAAAAAAFLlAAAAAAABUtUAAAAAAAFa4QAAAAAAAkrhAAAAAAABOtkAAAAAAABC4QAAAAAAA0LZAAAAAAAAKuUAAAAAAAEy9QAAAAAAAgLtAAAAAAAAdwEAAAAAAAMS9QAAAAAAA4L9AAAAAAAB4vkAAAAAAACK6QAAAAAAABr1AAAAAAAAQuEAAAAAAAJy9QAAAAAAA9r1AAAAAAABSvEAAAAAAAIK+QAAAAAAAqr5AAAAAAADMv0AAAAAAANq7QAAAAAAAfr1AAAAAAADHwEAAAAAAAJi8QAAAAAAA1LxAAAAAAADOvUAAAAAAAIS8QAAAAAAA9r1AAAAAAAA2ukAAAAAAALi6QAAAAAAA\u002fsBAAAAAAAAMvEAAAAAAANC7QAAAAAAAQr1AAAAAAACgvkAAAAAAAJq6QAAAAAAAjrxAAAAAAAB6vEAAAAAAAJy9QAAAAAAALr1AAAAAAACEvEAAAAAAAF7AQAAAAAAAGMBAAAAAAAD2vUAAAAAAAMS9QAAAAAAA9LpAAAAAAAC2vEAAAAAAALa8QAAAAAAAhrpAAAAAAACAu0AAAAAAAPq+QA=="},"xaxis":"x","y":{"dtype":"f8","bdata":"ZmZmZmZmDkAzMzMzMzMPQGZmZmZmZhJAAAAAAAAAEkAAAAAAAAASQM3MzMzMzBBAAAAAAAAAEkDNzMzMzMwQQM3MzMzMzBBAzczMzMzMEkAAAAAAAAD4f2ZmZmZmZhJAAAAAAAAAFEAAAAAAAAAQQJqZmZmZmRNAMzMzMzMzC0DNzMzMzMwQQDMzMzMzMw9AAAAAAAAAEEAAAAAAAAAQQAAAAAAAABJAzczMzMzMDEAzMzMzMzMLQJqZmZmZmRNAAAAAAAAAFEAAAAAAAAAQQGZmZmZmZgpAZmZmZmZmEEAAAAAAAAASQM3MzMzMzBBAmpmZmZmZEUDNzMzMzMwQQAAAAAAAAAxAAAAAAAAAEkAzMzMzMzMPQM3MzMzMzAxAzczMzMzMEEBmZmZmZmYOQJqZmZmZmQ1AZmZmZmZmEEBmZmZmZmYSQDMzMzMzMxNAAAAAAAAAEECamZmZmZkNQGZmZmZmZg5AAAAAAAAAFEBmZmZmZmYOQGZmZmZmZg5AZmZmZmZmEkAAAAAAAAAQQDMzMzMzMw9AAAAAAAAAEEBmZmZmZmYQQJqZmZmZmQ1AzczMzMzMEkAzMzMzMzMRQDMzMzMzMw9AzczMzMzMEEAzMzMzMzMPQGZmZmZmZg5AAAAAAAAA+H+amZmZmZkTQJqZmZmZmRNAAAAAAAAAEEDNzMzMzMwMQAAAAAAAAAxAZmZmZmZmEEAAAAAAAAAMQDMzMzMzMw9AzczMzMzMEEDNzMzMzMwQQM3MzMzMzBBAAAAAAAAAEEDNzMzMzMwQQM3MzMzMzBBAzczMzMzMEkDNzMzMzMwQQJqZmZmZmRFAzczMzMzMDEAAAAAAAAASQDMzMzMzMw9AMzMzMzMzEUAAAAAAAAAUQM3MzMzMzAxAAAAAAAAA+H+amZmZmZkRQAAAAAAAAAxAMzMzMzMzE0DNzMzMzMwQQM3MzMzMzBJAmpmZmZmZDUAAAAAAAAASQAAAAAAAAPh\u002fzczMzMzMEECamZmZmZkNQGZmZmZmZhBAZmZmZmZmDkAAAAAAAAASQGZmZmZmZg5AzczMzMzMEkDNzMzMzMwQQDMzMzMzMwtAMzMzMzMzB0AzMzMzMzMPQM3MzMzMzBJAzczMzMzMDEDNzMzMzMwQQAAAAAAAAPh\u002fmpmZmZmZEUAAAAAAAAD4fzMzMzMzMxNAMzMzMzMzC0AAAAAAAAAQQAAAAAAAABBAAAAAAAAAFEBmZmZmZmYQQAAAAAAAABRAzczMzMzMEEBmZmZmZmYQQAAAAAAAABBAAAAAAAAAEkAAAAAAAAAUQJqZmZmZmQ1AAAAAAAAADEDNzMzMzMwQQDMzMzMzMw9AMzMzMzMzD0DNzMzMzMwSQAAAAAAAABRAZmZmZmZmDkAzMzMzMzMRQDMzMzMzMxFAZmZmZmZmEEAzMzMzMzMPQM3MzMzMzAxAMzMzMzMzE0AzMzMzMzMRQJqZmZmZmRNAMzMzMzMzEUAAAAAAAAAUQGZmZmZmZg5AAAAAAAAAFEBmZmZmZmYSQM3MzMzMzBBAzczMzMzMDEAzMzMzMzMPQAAAAAAAABJAAAAAAAAAEEAzMzMzMzMRQAAAAAAAABBAZmZmZmZmEEAzMzMzMzMRQA=="},"yaxis":"y","type":"scatter"}],                        {"template":{"data":{"histogram2dcontour":[{"type":"histogram2dcontour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"choropleth":[{"type":"choropleth","colorbar":{"outlinewidth":0,"ticks":""}}],"histogram2d":[{"type":"histogram2d","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"heatmap":[{"type":"heatmap","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"contourcarpet":[{"type":"contourcarpet","colorbar":{"outlinewidth":0,"ticks":""}}],"contour":[{"type":"contour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"surface":[{"type":"surface","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"mesh3d":[{"type":"mesh3d","colorbar":{"outlinewidth":0,"ticks":""}}],"scatter":[{"fillpattern":{"fillmode":"overlay","size":10,"solidity":0.2},"type":"scatter"}],"parcoords":[{"type":"parcoords","line":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolargl":[{"type":"scatterpolargl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"bar":[{"error_x":{"color":"#2a3f5f"},"error_y":{"color":"#2a3f5f"},"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"bar"}],"scattergeo":[{"type":"scattergeo","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolar":[{"type":"scatterpolar","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"histogram":[{"marker":{"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"histogram"}],"scattergl":[{"type":"scattergl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatter3d":[{"type":"scatter3d","line":{"colorbar":{"outlinewidth":0,"ticks":""}},"marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattermap":[{"type":"scattermap","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterternary":[{"type":"scatterternary","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattercarpet":[{"type":"scattercarpet","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"carpet":[{"aaxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"baxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"type":"carpet"}],"table":[{"cells":{"fill":{"color":"#EBF0F8"},"line":{"color":"white"}},"header":{"fill":{"color":"#C8D4E3"},"line":{"color":"white"}},"type":"table"}],"barpolar":[{"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"barpolar"}],"pie":[{"automargin":true,"type":"pie"}]},"layout":{"autotypenumbers":"strict","colorway":["#636efa","#EF553B","#00cc96","#ab63fa","#FFA15A","#19d3f3","#FF6692","#B6E880","#FF97FF","#FECB52"],"font":{"color":"#2a3f5f"},"hovermode":"closest","hoverlabel":{"align":"left"},"paper_bgcolor":"white","plot_bgcolor":"#E5ECF6","polar":{"bgcolor":"#E5ECF6","angularaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"radialaxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"ternary":{"bgcolor":"#E5ECF6","aaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"baxis":{"gridcolor":"white","linecolor":"white","ticks":""},"caxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"coloraxis":{"colorbar":{"outlinewidth":0,"ticks":""}},"colorscale":{"sequential":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"sequentialminus":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"diverging":[[0,"#8e0152"],[0.1,"#c51b7d"],[0.2,"#de77ae"],[0.3,"#f1b6da"],[0.4,"#fde0ef"],[0.5,"#f7f7f7"],[0.6,"#e6f5d0"],[0.7,"#b8e186"],[0.8,"#7fbc41"],[0.9,"#4d9221"],[1,"#276419"]]},"xaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"yaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"scene":{"xaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"yaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"zaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2}},"shapedefaults":{"line":{"color":"#2a3f5f"}},"annotationdefaults":{"arrowcolor":"#2a3f5f","arrowhead":0,"arrowwidth":1},"geo":{"bgcolor":"white","landcolor":"#E5ECF6","subunitcolor":"white","showland":true,"showlakes":true,"lakecolor":"white"},"title":{"x":0.05}}},"xaxis":{"anchor":"y","domain":[0.0,1.0],"title":{"text":"Price per night (NPR)"}},"yaxis":{"anchor":"x","domain":[0.0,1.0],"title":{"text":"Guest rating (1\u20135)"}},"legend":{"title":{"text":"Room type"},"tracegroupgap":0,"itemsizing":"constant"},"title":{"text":"Price per night vs guest rating (bubble size = number of guests)"}},                        {"responsive": true}                    ).then(function(){

var gd = document.getElementById('3b31d08b-fd7d-4bd0-b534-4a33d6d2f005');
var x = new MutationObserver(function (mutations, observer) {{
        var display = window.getComputedStyle(gd).display;
        if (!display || display === 'none') {{
            console.log([gd, 'removed!']);
            Plotly.purge(gd);
            observer.disconnect();
        }}
}});

// Listen for the removal of the full notebook cells
var notebookContainer = gd.closest('#notebook-container');
if (notebookContainer) {{
    x.observe(notebookContainer, {childList: true});
}}

// Listen for the clearing of the current output cell
var outputEl = gd.closest('.output');
if (outputEl) {{
    x.observe(outputEl, {childList: true});
}}

                        })                };            </script>        </div>


### ✍️ Your turn

Make an interactive **bar chart** of the number of bookings per **booking_channel** (Walk-in, Phone, Facebook, Booking Website). Give it a title and labels.


```python
# ✍️ Write your code below
# Hint: counts = homestay["booking_channel"].value_counts().reset_index()
#       then px.bar(counts, x=..., y=...)


```

<details markdown="1">
<summary>👀 Show answer</summary>

```py
counts = homestay["booking_channel"].value_counts().reset_index()
counts.columns = ["booking_channel", "bookings"]
fig = px.bar(counts, x="booking_channel", y="bookings",
             title="Bookings by channel",
             labels={"booking_channel": "Channel", "bookings": "Number of bookings"})
fig.show()
```

</details>

## 5. Animation: watch the year go by

Plotly can add a **play button** and a **slider**. Each "frame" is one month.


```python
fig = px.bar(
    monthly,
    x="momo_type",
    y="revenue_npr",
    color="momo_type",
    animation_frame="month",
    range_y=[0, monthly["revenue_npr"].max() * 1.1],   # keep the y-axis fixed while animating
    title="Momo revenue month by month (press ▶ to play)",
    labels={"momo_type": "Momo type", "revenue_npr": "Revenue (NPR)"},
)
fig.show()
```


<div style="height:525px; width:100%;">            <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"></script><script>if (window.MathJax && window.MathJax.Hub && window.MathJax.Hub.Config) {window.MathJax.Hub.Config({SVG: {font: "STIX-Web"}});}</script>                <script>window.PlotlyConfig = {MathJaxConfig: 'local'};</script>
        <script charset="utf-8" src="https://cdn.plot.ly/plotly-4.1.1.min.js" integrity="sha256-O24V1F27f8pb0glCkelh3cVHLNiHAJ5gCaVtq2aNch8=" crossorigin="anonymous"></script>                <div id="54c4c70e-1d96-4b03-80fa-43725bc749f0" class="plotly-graph-div" style="height:100%; width:100%;"></div>            <script>                window.PLOTLYENV=window.PLOTLYENV || {};                                if (document.getElementById("54c4c70e-1d96-4b03-80fa-43725bc749f0")) {                    Plotly.newPlot(                        "54c4c70e-1d96-4b03-80fa-43725bc749f0",                        [{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"gLsKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"YOAKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"1McJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"wF0FAA=="},"yaxis":"y","type":"bar"}],                        {"template":{"data":{"histogram2dcontour":[{"type":"histogram2dcontour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"choropleth":[{"type":"choropleth","colorbar":{"outlinewidth":0,"ticks":""}}],"histogram2d":[{"type":"histogram2d","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"heatmap":[{"type":"heatmap","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"contourcarpet":[{"type":"contourcarpet","colorbar":{"outlinewidth":0,"ticks":""}}],"contour":[{"type":"contour","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"surface":[{"type":"surface","colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]}],"mesh3d":[{"type":"mesh3d","colorbar":{"outlinewidth":0,"ticks":""}}],"scatter":[{"fillpattern":{"fillmode":"overlay","size":10,"solidity":0.2},"type":"scatter"}],"parcoords":[{"type":"parcoords","line":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolargl":[{"type":"scatterpolargl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"bar":[{"error_x":{"color":"#2a3f5f"},"error_y":{"color":"#2a3f5f"},"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"bar"}],"scattergeo":[{"type":"scattergeo","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterpolar":[{"type":"scatterpolar","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"histogram":[{"marker":{"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"histogram"}],"scattergl":[{"type":"scattergl","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatter3d":[{"type":"scatter3d","line":{"colorbar":{"outlinewidth":0,"ticks":""}},"marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattermap":[{"type":"scattermap","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scatterternary":[{"type":"scatterternary","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"scattercarpet":[{"type":"scattercarpet","marker":{"colorbar":{"outlinewidth":0,"ticks":""}}}],"carpet":[{"aaxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"baxis":{"endlinecolor":"#2a3f5f","gridcolor":"white","linecolor":"white","minorgridcolor":"white","startlinecolor":"#2a3f5f"},"type":"carpet"}],"table":[{"cells":{"fill":{"color":"#EBF0F8"},"line":{"color":"white"}},"header":{"fill":{"color":"#C8D4E3"},"line":{"color":"white"}},"type":"table"}],"barpolar":[{"marker":{"line":{"color":"#E5ECF6","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"barpolar"}],"pie":[{"automargin":true,"type":"pie"}]},"layout":{"autotypenumbers":"strict","colorway":["#636efa","#EF553B","#00cc96","#ab63fa","#FFA15A","#19d3f3","#FF6692","#B6E880","#FF97FF","#FECB52"],"font":{"color":"#2a3f5f"},"hovermode":"closest","hoverlabel":{"align":"left"},"paper_bgcolor":"white","plot_bgcolor":"#E5ECF6","polar":{"bgcolor":"#E5ECF6","angularaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"radialaxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"ternary":{"bgcolor":"#E5ECF6","aaxis":{"gridcolor":"white","linecolor":"white","ticks":""},"baxis":{"gridcolor":"white","linecolor":"white","ticks":""},"caxis":{"gridcolor":"white","linecolor":"white","ticks":""}},"coloraxis":{"colorbar":{"outlinewidth":0,"ticks":""}},"colorscale":{"sequential":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"sequentialminus":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"diverging":[[0,"#8e0152"],[0.1,"#c51b7d"],[0.2,"#de77ae"],[0.3,"#f1b6da"],[0.4,"#fde0ef"],[0.5,"#f7f7f7"],[0.6,"#e6f5d0"],[0.7,"#b8e186"],[0.8,"#7fbc41"],[0.9,"#4d9221"],[1,"#276419"]]},"xaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"yaxis":{"gridcolor":"white","linecolor":"white","ticks":"","title":{"standoff":15},"zerolinecolor":"white","automargin":true,"zerolinewidth":2},"scene":{"xaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"yaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2},"zaxis":{"backgroundcolor":"#E5ECF6","gridcolor":"white","linecolor":"white","showbackground":true,"ticks":"","zerolinecolor":"white","gridwidth":2}},"shapedefaults":{"line":{"color":"#2a3f5f"}},"annotationdefaults":{"arrowcolor":"#2a3f5f","arrowhead":0,"arrowwidth":1},"geo":{"bgcolor":"white","landcolor":"#E5ECF6","subunitcolor":"white","showland":true,"showlakes":true,"lakecolor":"white"},"title":{"x":0.05}}},"xaxis":{"anchor":"y","domain":[0.0,1.0],"title":{"text":"Momo type"},"categoryorder":"array","categoryarray":["Buff","Chicken","Jhol","Veg"]},"yaxis":{"anchor":"x","domain":[0.0,1.0],"title":{"text":"Revenue (NPR)"},"range":[0,844360.0000000001]},"legend":{"title":{"text":"Momo type"},"tracegroupgap":0},"title":{"text":"Momo revenue month by month (press \u25b6 to play)"},"barmode":"relative","updatemenus":[{"buttons":[{"args":[null,{"frame":{"duration":500,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":500,"easing":"linear"}}],"label":"&#9654;","method":"animate"},{"args":[[null],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"&#9724;","method":"animate"}],"direction":"left","pad":{"r":10,"t":70},"showactive":false,"type":"buttons","x":0.1,"xanchor":"right","y":0,"yanchor":"top"}],"sliders":[{"active":0,"currentvalue":{"prefix":"month="},"len":0.9,"pad":{"b":10,"t":60},"steps":[{"args":[["2025-01"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-01","method":"animate"},{"args":[["2025-02"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-02","method":"animate"},{"args":[["2025-03"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-03","method":"animate"},{"args":[["2025-04"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-04","method":"animate"},{"args":[["2025-05"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-05","method":"animate"},{"args":[["2025-06"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-06","method":"animate"},{"args":[["2025-07"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-07","method":"animate"},{"args":[["2025-08"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-08","method":"animate"},{"args":[["2025-09"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-09","method":"animate"},{"args":[["2025-10"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-10","method":"animate"},{"args":[["2025-11"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-11","method":"animate"},{"args":[["2025-12"],{"frame":{"duration":0,"redraw":true},"mode":"immediate","fromcurrent":true,"transition":{"duration":0,"easing":"linear"}}],"label":"2025-12","method":"animate"}],"x":0.1,"xanchor":"left","y":0,"yanchor":"top"}]},                        {"responsive": true}                    ).then(function(){
                            Plotly.addFrames('54c4c70e-1d96-4b03-80fa-43725bc749f0', [{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"gLsKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"YOAKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"1McJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-01\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"wF0FAA=="},"yaxis":"y","type":"bar"}],"name":"2025-01"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-02\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"gKMJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-02\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"wFkJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-02\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"LIAIAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-02\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"ONcEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-02"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-03\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"wNoKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-03\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"qPMJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-03\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"IBMJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-03\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"lPgEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-03"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-04\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"oJcJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-04\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"UPcIAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-04\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"5LkHAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-04\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"gJQEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-04"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-05\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"oOIJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-05\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"kBYJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-05\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"3NEGAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-05\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"nJsEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-05"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-06\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"IGMJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-06\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"QLcIAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-06\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"KB0GAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-06\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"tDMEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-06"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-07\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"QD4JAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-07\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"0AMJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-07\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"tFQGAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-07\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"EDIEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-07"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-08\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"wKkJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-08\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"eEwJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-08\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"+KYGAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-08\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"3G8EAA=="},"yaxis":"y","type":"bar"}],"name":"2025-08"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-09\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"oL8JAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-09\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"+D8JAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-09\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"KNEGAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-09\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"HEQEAA=="},"yaxis":"y","type":"bar"}],"name":"2025-09"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-10\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"oDYLAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-10\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"QA8LAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-10\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"3EcJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-10\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"yK8FAA=="},"yaxis":"y","type":"bar"}],"name":"2025-10"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-11\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"IFwLAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-11\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"cLYLAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-11\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"xG0KAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-11\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"8DEGAA=="},"yaxis":"y","type":"bar"}],"name":"2025-11"},{"data":[{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-12\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Buff","marker":{"color":"#636efa","pattern":{"shape":""}},"name":"Buff","orientation":"v","showlegend":true,"textposition":"auto","x":["Buff"],"xaxis":"x","y":{"dtype":"i4","bdata":"gMAKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-12\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Chicken","marker":{"color":"#EF553B","pattern":{"shape":""}},"name":"Chicken","orientation":"v","showlegend":true,"textposition":"auto","x":["Chicken"],"xaxis":"x","y":{"dtype":"i4","bdata":"gDQKAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-12\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Jhol","marker":{"color":"#00cc96","pattern":{"shape":""}},"name":"Jhol","orientation":"v","showlegend":true,"textposition":"auto","x":["Jhol"],"xaxis":"x","y":{"dtype":"i4","bdata":"nMMJAA=="},"yaxis":"y","type":"bar"},{"hovertemplate":"Momo type=%{x}\u003cbr\u003emonth=2025-12\u003cbr\u003eRevenue (NPR)=%{y}\u003cextra\u003e\u003c\u002fextra\u003e","legendgroup":"Veg","marker":{"color":"#ab63fa","pattern":{"shape":""}},"name":"Veg","orientation":"v","showlegend":true,"textposition":"auto","x":["Veg"],"xaxis":"x","y":{"dtype":"i4","bdata":"FHMFAA=="},"yaxis":"y","type":"bar"}],"name":"2025-12"}]);
                        }).then(function(){

var gd = document.getElementById('54c4c70e-1d96-4b03-80fa-43725bc749f0');
var x = new MutationObserver(function (mutations, observer) {{
        var display = window.getComputedStyle(gd).display;
        if (!display || display === 'none') {{
            console.log([gd, 'removed!']);
            Plotly.purge(gd);
            observer.disconnect();
        }}
}});

// Listen for the removal of the full notebook cells
var notebookContainer = gd.closest('#notebook-container');
if (notebookContainer) {{
    x.observe(notebookContainer, {childList: true});
}}

// Listen for the clearing of the current output cell
var outputEl = gd.closest('.output');
if (outputEl) {{
    x.observe(outputEl, {childList: true});
}}

                        })                };            </script>        </div>


<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Charts are interactive when you run them</p>

On the course website and in Colab, every Plotly chart above is interactive. If a chart ever appears blank (for example, on a computer without internet, because Plotly loads its code from the web), simply run the notebook in Colab. You can also save any chart as a stand-alone web page with `fig.write_html("chart.html")` and send it to someone.

</div>

## 6. Streamlit: your analysis as a web app

<div class="admonition analogy" markdown="1">
<p class="admonition-title">🍛 Nepali analogy: from home kitchen to momo stall</p>

Your notebook is your **home kitchen**: you cook, taste and experiment, and only you eat there. **Streamlit** turns it into a **momo stall on the street**: anyone with the link can walk up, choose what they want (filters), and get served instantly, without seeing the messy kitchen.

</div>

**Streamlit** is a Python library. You write a normal `.py` file, use commands like `st.title`, `st.metric` and `st.selectbox`, and Streamlit turns it into a web page with filters. No HTML or web design needed.

Here is a complete dashboard for the Chitlang homestay data, about 40 lines. Read it top to bottom; the comments explain each part.

```py
# app.py — Chitlang Homestay Dashboard
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Chitlang Homestay Dashboard", layout="wide")
st.title("🏡 Chitlang Homestay Dashboard (2025)")

# 1) Load the data once and remember it (cache) so the app stays fast
@st.cache_data
def load():
    url = "https://raw.githubusercontent.com/Aayush181509/MSAI-Tech510/main/data/chitlang_homestay.csv"
    df = pd.read_csv(url, parse_dates=["check_in"])
    df["month"] = df["check_in"].dt.month
    return df

df = load()

# 2) Sidebar filters: room type and month range
st.sidebar.header("Filters")
rooms = st.sidebar.multiselect("Room type", sorted(df["room_type"].unique()),
                               default=sorted(df["room_type"].unique()))
months = st.sidebar.slider("Month", 1, 12, (1, 12))
view = df[df["room_type"].isin(rooms) & df["month"].between(*months)]

# 3) KPI cards across the top
c1, c2, c3 = st.columns(3)
c1.metric("Bookings", f"{len(view):,}")
c2.metric("Revenue (NPR)", f"{view['total_bill_npr'].sum():,.0f}")
c3.metric("Average rating", f"{view['rating'].mean():.2f} ⭐")

# 4) Two charts side by side
left, right = st.columns(2)
by_month = view.groupby("month", as_index=False)["total_bill_npr"].sum()
left.plotly_chart(px.line(by_month, x="month", y="total_bill_npr", markers=True,
                          title="Revenue by month",
                          labels={"total_bill_npr": "Revenue (NPR)"}), use_container_width=True)
by_origin = view["guest_origin"].value_counts().reset_index()
by_origin.columns = ["guest_origin", "bookings"]
right.plotly_chart(px.bar(by_origin, x="guest_origin", y="bookings",
                          title="Where do guests come from?"), use_container_width=True)

# 5) The filtered data, for anyone who wants the details
st.dataframe(view.head(50))
```

### How to run it on your own computer

```py
# 1. Install Streamlit once (in a terminal / command prompt)
pip install streamlit plotly pandas

# 2. Save the code above as app.py, then run:
streamlit run app.py

# 3. Your browser opens at http://localhost:8501 with the dashboard.
```

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 Saving app.py from a notebook</p>

In a Jupyter or Colab cell, you can save the code to a file by putting a magic line at the top of the cell:

```py
%%writefile app.py
import pandas as pd
import streamlit as st
# ... the rest of the app ...
```

Running Streamlit *inside* Colab is awkward (it needs a tunnel), so the easiest path is to build the app on your laptop or deploy it for free (below).

</div>

### Share it free: Streamlit Community Cloud

1. Create a free **GitHub** account and upload `app.py` plus a `requirements.txt` file listing `streamlit`, `pandas` and `plotly`.
2. Go to **share.streamlit.io**, sign in with GitHub, and click **"Create app"**.
3. Pick your repository and `app.py`, then click **Deploy**.
4. In a minute you get a public link like `https://your-app-name.streamlit.app` to send to your instructor or client.

<div class="admonition danger" markdown="1">
<p class="admonition-title">🚨 Privacy reminder</p>

A deployed app is usually **public**. Only deploy synthetic, anonymised or public data, never real customer or loan records.

</div>

## 7. Power BI: dashboards without code

**Power BI Desktop** is Microsoft's free tool for building dashboards by clicking and dragging. It is very common in Nepali banks, NGOs, telecoms and corporate offices, so it is a valuable skill for your CV.

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Windows only</p>

**Power BI Desktop runs only on Windows.** Mac users can use a Windows virtual machine (VM), a lab computer, or the browser-based **Power BI service** (app.powerbi.com, needs a work or school account). A completely free browser alternative is **Looker Studio** (lookerstudio.google.com) from Google, which works on any computer and connects to Google Sheets and CSV files.

</div>

### Step-by-step click path: from CSV to a published dashboard

1. **Get Data → Text/CSV** → choose `chitlang_homestay.csv` → click **Transform Data** (not "Load" yet).
2. **Power Query (cleaning):** check each column's type (`check_in` = Date, prices = Decimal Number), remove empty rows, rename columns, add a **Month** column (*Add Column → Date → Month → Name of Month*). Click **Close & Apply**.
3. **Model view:** if you have more than one table (for example, a room price list), drag a line between matching columns (`room_type` ↔ `room_type`) to create a **relationship**.
4. **Report view → Visuals:** add a **Card** for total revenue, a **Line chart** (Month on the X-axis, `total_bill_npr` on Y), a **Clustered bar chart** (`guest_origin` vs count of bookings) and a **Table**.
5. **Slicers:** add a Slicer visual for `room_type` and another for Month. Clicking a slicer filters every visual on the page.
6. **A DAX measure:** on the Home ribbon click **New measure** and type:

```py
Total Revenue = SUM(chitlang_homestay[total_bill_npr])
Average Rating = AVERAGE(chitlang_homestay[rating])
```

7. Use the measures in your Cards. Format: one colour theme, clear titles with units (NPR).
8. **Publish:** *Home → Publish* to the Power BI service, then share the link with your team (requires an account from your organisation).

### Power BI ↔ Python: you already know the ideas

| Power BI | Python equivalent you learned |
|---|---|
| Get Data → CSV | `pd.read_csv("file.csv")` |
| Power Query (change type, remove rows, rename) | pandas cleaning: `astype`, `dropna`, `rename` (Session 1.3) |
| Model / relationships | `df.merge(...)` or an SQL `JOIN` |
| Measure: `SUM(table[column])` | `df.groupby(...)["column"].sum()` |
| Slicer | A filter: `df[df["room_type"] == "Deluxe"]` |
| Visual (bar, line, card) | `px.bar`, `px.line`, a printed KPI number |
| Publish to service | Deploy to Streamlit Community Cloud |

## 8. ✅ Dashboard design checklist

<div class="admonition tip" markdown="1">
<p class="admonition-title">💡 A good dashboard...</p>

- [ ] Has **one clear audience** in mind (the homestay owner? the bank manager?) and answers *their* questions.
- [ ] Shows **3–4 KPIs at the top** (big numbers: total revenue, bookings, average rating).
- [ ] Has **3–5 visuals**, not 15. Every chart earns its place.
- [ ] Uses **consistent colours** (Deluxe is always the same colour on every chart).
- [ ] Gives every chart a **title** that says the insight, with **units** (NPR, nights, %).
- [ ] Puts **filters/slicers** in one place (the left sidebar or the top).
- [ ] Reads **top-left to bottom-right**: most important information first.
- [ ] Has been **tested by someone else** who was not involved in making it.

</div>

## 🎲 Class activity: "Paper dashboard"

<div class="admonition activity" markdown="1">
<p class="admonition-title">🎲 Class activity (20 minutes, groups of 3–4)</p>

1. Each group gets an A3 sheet and markers. Your "client" is a **Chitlang homestay owner** who wants to decide when to run discounts and where to advertise.
2. Sketch a one-page dashboard: KPI boxes at the top, 3–5 charts, and the filters.
3. Swap sheets with another group. They play the owner and must answer, using only your sketch: *"Which month is quietest?"* and *"Is Facebook worth paying for?"*
4. Score each other against the design checklist above. The highest-scoring group builds their sketch in Plotly or Streamlit next class.

</div>

## ⚠️ Common mistakes

<div class="admonition warning" markdown="1">
<p class="admonition-title">⚠️ Watch out</p>

- **Too many charts** on one page. If everything is important, nothing is.
- **Different colours** for the same category on different charts.
- **Forgetting units** in titles and axis labels.
- **Pie charts with 12 slices.** Use a sorted bar chart instead.
- **Streamlit:** writing `streamlit run app.py` *inside* a Python cell instead of a terminal.
- **Publishing private data** on a public Streamlit or Power BI link.

</div>

## ✅ Quick quiz

**1.** Name two things a user can do with a Plotly chart that they cannot do with a Matplotlib PNG.

<details markdown="1">
<summary>👀 Answer</summary>

Any two of: hover to see exact values, zoom in, hide/show categories via the legend, play an animation, download the view.

</details>

**2.** What does Streamlit do, in one sentence?

<details markdown="1">
<summary>👀 Answer</summary>

It turns a Python script into an interactive web app with filters and charts, without writing HTML.

</details>

**3.** In Power BI, what is the Python equivalent of a slicer? Of a measure like `SUM(...)`?

<details markdown="1">
<summary>👀 Answer</summary>

A slicer is a **filter** (`df[df["col"] == value]`). A `SUM` measure is like `df.groupby(...)["col"].sum()` or `df["col"].sum()`.

</details>

**4.** Your friend has a MacBook and wants to learn Power BI. What are their options?

<details markdown="1">
<summary>👀 Answer</summary>

Use a Windows virtual machine or a lab PC for Power BI Desktop, use the browser-based Power BI service, or learn the free browser-based alternative **Looker Studio**.

</details>

## 📝 Use it in your project

- [ ] Decide your **audience** and write down the 3 questions your dashboard must answer.
- [ ] Build **at least 3 interactive Plotly charts** with titles, units and hover details.
- [ ] Optional but impressive: wrap them in a **Streamlit app** with a sidebar filter and KPI metrics, and deploy it.
- [ ] Or build the same dashboard in **Power BI** / **Looker Studio**, and include screenshots in your report.
- [ ] Check it against the **design checklist** and ask a classmate to test it.

## 📚 Go further

- [Plotly Express documentation](https://plotly.com/python/plotly-express/): a gallery of every chart type with copy-paste examples.
- [Streamlit: Get started](https://docs.streamlit.io/get-started) and the [Streamlit gallery](https://streamlit.io/gallery) for ideas.
- [Microsoft Learn: Get started with Power BI](https://learn.microsoft.com/en-us/training/powerplatform/power-bi) (free, step by step).
- [Looker Studio help centre](https://support.google.com/looker-studio).

## 🗣️ New words

| Word | Plain meaning |
|---|---|
| Interactive chart | A chart you can hover, zoom and filter |
| Dashboard | One screen of KPIs and charts that answers a business question |
| KPI | Key performance indicator: an important headline number |
| Plotly Express | A Python library for interactive charts in one line |
| Streamlit | A Python library that turns a script into a web app |
| Deploy | Put your app online so others can use it with a link |
| Power BI | Microsoft's point-and-click dashboard tool |
| Power Query | Power BI's data-cleaning window |
| DAX measure | A Power BI formula, such as `SUM(...)`, that recalculates as you filter |
| Slicer | A Power BI filter button that changes every visual on the page |
