"""Generate the synthetic teaching datasets used in TECH 510.

All data is SYNTHETIC (made up with a fixed random seed) but shaped to feel
like real Nepali business data. Re-running this script always produces the
same files, so notebooks and docs stay reproducible.

Usage:
    python scripts/make_datasets.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(510)

CITIES = ["Kathmandu", "Lalitpur", "Bhaktapur", "Pokhara", "Chitlang", "Hetauda", "Biratnagar"]
CITY_W = [0.32, 0.15, 0.10, 0.15, 0.08, 0.08, 0.12]
FIRST = ["Aarati", "Bikash", "Sita", "Ram", "Gita", "Hari", "Sunita", "Prakash", "Anjali",
         "Suman", "Pooja", "Nabin", "Kabita", "Rajesh", "Srijana", "Dipesh", "Manisha",
         "Bishal", "Rita", "Sagar"]
LAST = ["Shrestha", "Gurung", "Tamang", "Thapa", "Rai", "Maharjan", "Karki", "Adhikari",
        "Sharma", "Magar", "Limbu", "Bhandari", "Pokharel", "Joshi", "Khadka"]


def names(n):
    return [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n)]


# ---------------------------------------------------------------------------
# 1. Digital wallet invoices (clean) - Module 1 Session 2
# ---------------------------------------------------------------------------
def invoices(n=600):
    customers = names(60)
    cats = {
        "Groceries": (800, 6000),
        "Electricity Bill": (500, 4000),
        "Mobile Recharge": (100, 1000),
        "Internet Bill": (1000, 2500),
        "Tuition Fee": (5000, 40000),
        "Hotel Booking": (2500, 15000),
        "Bus Ticket": (600, 2500),
    }
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    cat = rng.choice(list(cats), n, p=[0.25, 0.15, 0.2, 0.1, 0.08, 0.1, 0.12])
    amount = [round(rng.uniform(*cats[c]), -1) for c in cat]
    method = rng.choice(["eSewa", "Khalti", "Bank Transfer", "Cash"], n, p=[0.4, 0.25, 0.2, 0.15])
    status = rng.choice(["Paid", "Pending", "Late"], n, p=[0.75, 0.1, 0.15])
    df = pd.DataFrame({
        "invoice_id": [f"INV-{1000 + i}" for i in range(n)],
        "date": dates.strftime("%Y-%m-%d"),
        "customer": rng.choice(customers, n),
        "city": rng.choice(CITIES, n, p=CITY_W),
        "category": cat,
        "payment_method": method,
        "amount_npr": amount,
        "status": status,
    }).sort_values("date").reset_index(drop=True)
    df.to_csv(OUT / "wallet_invoices.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 2. Messy version of the invoices - Module 1 Session 3
# ---------------------------------------------------------------------------
def messy_invoices(clean):
    df = clean.sample(400, random_state=1).reset_index(drop=True).copy()
    d = pd.to_datetime(df["date"])
    fmt = rng.choice(3, len(df), p=[0.5, 0.3, 0.2])
    df["date"] = [
        x.strftime("%Y-%m-%d") if f == 0 else x.strftime("%d/%m/%Y") if f == 1 else x.strftime("%b %d %Y")
        for x, f in zip(d, fmt)
    ]
    city_variants = {"Kathmandu": ["kathmandu", "KTM", " Kathmandu "], "Pokhara": ["pokhara", "Pokhara "],
                     "Lalitpur": ["Patan", "lalitpur"]}
    for i in rng.choice(len(df), 60, replace=False):
        c = df.at[i, "city"]
        if c in city_variants:
            df.at[i, "city"] = rng.choice(city_variants[c])
    amt = df["amount_npr"].astype(object)
    for i in rng.choice(len(df), 50, replace=False):
        amt[i] = f"Rs. {int(amt[i]):,}"
    amt[rng.choice(len(df), 30, replace=False)] = np.nan
    df["amount_npr"] = amt
    df.loc[rng.choice(len(df), 15, replace=False), "payment_method"] = np.nan
    df.loc[rng.choice(len(df), 12, replace=False), "status"] = rng.choice(["paid", "PAID", "late"], 12)
    df = pd.concat([df, df.sample(25, random_state=2)]).sample(frac=1, random_state=3).reset_index(drop=True)
    df.to_csv(OUT / "wallet_invoices_messy.csv", index=False)


# ---------------------------------------------------------------------------
# 3. Chitlang homestay bookings - Module 2 (EDA, Matplotlib, Seaborn)
# ---------------------------------------------------------------------------
def homestay(n=700):
    check_in = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    month = check_in.month
    room = rng.choice(["Standard", "Deluxe", "Family Cottage"], n, p=[0.5, 0.3, 0.2])
    base = pd.Series(room).map({"Standard": 2500, "Deluxe": 4000, "Family Cottage": 6000}).to_numpy()
    peak = np.isin(month, [10, 11, 12, 3, 4])  # Dashain/Tihar/winter & spring
    price = base * np.where(peak, 1.25, 1.0) * rng.normal(1, 0.06, n)
    weekend = check_in.day_of_week.isin([4, 5])  # Friday & Saturday are the Nepali weekend
    nights = np.clip(rng.poisson(np.where(weekend, 1.6, 1.2)) + 1, 1, 6)
    guests = np.where(room == "Family Cottage", rng.integers(3, 7, n), rng.integers(1, 4, n))
    origin = rng.choice(["Kathmandu Valley", "Other Nepal", "India", "Other International"], n,
                        p=[0.55, 0.2, 0.15, 0.1])
    channel = rng.choice(["Walk-in", "Phone", "Facebook", "Booking Website"], n, p=[0.15, 0.3, 0.35, 0.2])
    rating = np.clip(np.round(rng.normal(4.2, 0.5, n) - (nights > 3) * 0.2, 1), 1, 5)
    activities = rng.choice(["None", "Strawberry Picking", "Kulekhani Boating", "Hiking", "Wine Tasting"], n)
    df = pd.DataFrame({
        "booking_id": [f"CH-{2000 + i}" for i in range(n)],
        "check_in": check_in.strftime("%Y-%m-%d"),
        "nights": nights,
        "guests": guests,
        "room_type": room,
        "guest_origin": origin,
        "booking_channel": channel,
        "price_per_night_npr": np.round(price, -1),
        "activity": activities,
        "rating": rating,
    })
    df["total_bill_npr"] = df["nights"] * df["price_per_night_npr"]
    df.loc[rng.choice(n, 20, replace=False), "rating"] = np.nan  # guests who did not rate
    df.sort_values("check_in").reset_index(drop=True).to_csv(OUT / "chitlang_homestay.csv", index=False)


# ---------------------------------------------------------------------------
# 4. Momo shop daily sales - line charts, regression
# ---------------------------------------------------------------------------
def momo(days=365):
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    temp = 18 + 9 * np.sin((dates.day_of_year - 100) / 365 * 2 * np.pi) + rng.normal(0, 2, days)
    festival = dates.month.isin([10, 11]) & (rng.random(days) < 0.35)
    weekend = dates.day_of_week.isin([4, 5])
    rows = []
    for momo_type, base, price in [("Buff", 120, 160), ("Chicken", 90, 200), ("Veg", 60, 140), ("Jhol", 70, 180)]:
        cold_boost = (25 - temp) * (2.5 if momo_type == "Jhol" else 1.0)
        plates = base + cold_boost + weekend * 25 + festival * 40 + rng.normal(0, 12, days)
        for d, p, t, f, w in zip(dates, np.clip(plates, 5, None).round(), temp, festival, weekend):
            rows.append([d.strftime("%Y-%m-%d"), d.day_name(), momo_type, int(p), price,
                         round(t, 1), bool(f), bool(w)])
    df = pd.DataFrame(rows, columns=["date", "weekday", "momo_type", "plates_sold", "price_npr",
                                     "temperature_c", "is_festival", "is_weekend"])
    df["revenue_npr"] = df["plates_sold"] * df["price_npr"]
    df.to_csv(OUT / "momo_shop_sales.csv", index=False)


# ---------------------------------------------------------------------------
# 5. Cooperative loan repayment - classification (KNN, logistic regression)
# ---------------------------------------------------------------------------
def loans(n=800):
    age = rng.integers(21, 65, n)
    occupation = rng.choice(["Farmer", "Shop Owner", "Teacher", "Driver", "Remittance Family", "Civil Servant"],
                            n, p=[0.25, 0.2, 0.12, 0.13, 0.2, 0.1])
    income = rng.normal(pd.Series(occupation).map({
        "Farmer": 25000, "Shop Owner": 45000, "Teacher": 40000, "Driver": 30000,
        "Remittance Family": 55000, "Civil Servant": 50000}).to_numpy(), 8000).clip(10000).round(-2)
    loan = (rng.uniform(2, 12, n) * income).round(-3)
    term = rng.choice([12, 24, 36, 48], n)
    prev_late = rng.poisson(0.8, n)
    emi_ratio = loan / term / income
    logit = -2.2 + 4.0 * emi_ratio + 0.7 * prev_late - 0.01 * (age - 40)
    late = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    pd.DataFrame({
        "member_id": [f"M-{3000 + i}" for i in range(n)],
        "age": age,
        "occupation": occupation,
        "district": rng.choice(["Makwanpur", "Kathmandu", "Lalitpur", "Chitwan", "Kaski"], n),
        "monthly_income_npr": income,
        "loan_amount_npr": loan,
        "loan_term_months": term,
        "previous_late_payments": prev_late,
        "repaid_late": late,
    }).to_csv(OUT / "cooperative_loans.csv", index=False)


# ---------------------------------------------------------------------------
# 6. Supermarket customers - clustering (K-Means)
# ---------------------------------------------------------------------------
def customers():
    groups = [  # (n, annual spend, visits/month, age)
        (120, 40000, 2, 45),    # occasional shoppers
        (90, 180000, 8, 38),    # loyal families
        (70, 90000, 12, 26),    # young frequent snackers
        (40, 450000, 4, 50),    # big-basket bulk buyers
    ]
    rows = []
    for n, spend, visits, age in groups:
        rows.append(pd.DataFrame({
            "annual_spend_npr": rng.normal(spend, spend * 0.18, n).clip(5000).round(-2),
            "visits_per_month": rng.normal(visits, 1.5, n).clip(1).round(1),
            "age": rng.normal(age, 6, n).clip(18, 75).round(),
        }))
    df = pd.concat(rows).sample(frac=1, random_state=4).reset_index(drop=True)
    df.insert(0, "customer_id", [f"C-{4000 + i}" for i in range(len(df))])
    df["avg_basket_npr"] = (df["annual_spend_npr"] / (df["visits_per_month"] * 12)).round(-1)
    df.to_csv(OUT / "supermarket_customers.csv", index=False)


# ---------------------------------------------------------------------------
# 7. Unseen lab dataset A - school results (Module 1 Session 5 lab)
# ---------------------------------------------------------------------------
def school(n=300):
    hours = rng.uniform(0, 4, n).round(1)
    attendance = rng.uniform(55, 100, n).round()
    tuition = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    score = (35 + hours * 8 + (attendance - 55) * 0.5 + (tuition == "Yes") * 5 + rng.normal(0, 7, n)).clip(0, 100)
    df = pd.DataFrame({
        "student_id": [f"S-{5000 + i}" for i in range(n)],
        "district": rng.choice(["Makwanpur", "Kathmandu", "Dhading", "Sindhuli"], n),
        "school_type": rng.choice(["Community", "Institutional"], n, p=[0.6, 0.4]),
        "gender": rng.choice(["Female", "Male"], n),
        "study_hours_per_day": hours,
        "attendance_pct": attendance,
        "extra_tuition": tuition,
        "math_score": score.round(),
        "science_score": (score + rng.normal(0, 8, n)).clip(0, 100).round(),
    })
    df.loc[rng.choice(n, 15, replace=False), "attendance_pct"] = np.nan
    df.loc[rng.choice(n, 8, replace=False), "science_score"] = np.nan
    df = pd.concat([df, df.sample(6, random_state=5)]).reset_index(drop=True)
    df.to_csv(OUT / "school_results.csv", index=False)


# ---------------------------------------------------------------------------
# 8. Unseen lab dataset B - Chitlang wine & cheese shop (Module 2 Session 5 lab)
# ---------------------------------------------------------------------------
def wine():
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    rows = []
    for product, base, price in [("Kiwi Wine", 300, 1200), ("Apple Wine", 220, 1000),
                                 ("Local Cheese", 400, 650), ("Strawberry Jam", 250, 350)]:
        for m in months:
            season = 1.4 if m.month in [10, 11, 12] else 1.15 if m.month in [3, 4] else 0.9 if m.month in [6, 7, 8] else 1.0
            growth = 1 + 0.01 * ((m.year - 2024) * 12 + m.month)
            units = int(base * season * growth * rng.normal(1, 0.08))
            rows.append([m.strftime("%Y-%m"), product, units, price, units * price,
                         rng.choice(["Shop", "Online", "Hotel Supply"], p=[0.6, 0.2, 0.2])])
    pd.DataFrame(rows, columns=["month", "product", "units_sold", "unit_price_npr", "revenue_npr",
                                "main_channel"]).to_csv(OUT / "chitlang_wine_sales.csv", index=False)


if __name__ == "__main__":
    clean = invoices()
    messy_invoices(clean)
    homestay()
    momo()
    loans()
    customers()
    school()
    wine()
    for f in sorted(OUT.glob("*.csv")):
        print(f"{f.name:32s} {len(pd.read_csv(f)):5d} rows")
