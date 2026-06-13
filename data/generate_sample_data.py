"""
generate_sample_data.py

I didn't have the actual Kaggle "Amazon Reviews Dataset" handy, so this
script just creates a realistic-looking sample CSV with the same columns
the rest of the project expects:

    user_id, product_id, product_name, rating, review_text, timestamp

If you already have the real dataset, just drop it in data/amazon_reviews.csv
with these same column names and skip this script entirely.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# A small catalog of electronics-ish products (good for KNN demo)
products = [
    "Apple AirPods Pro",
    "Samsung Galaxy Buds 2",
    "Sony WF-1000XM4 Earbuds",
    "JBL Tune 230NC Earbuds",
    "Boat Airdopes 141",
    "OnePlus Buds Z2",
    "Apple Watch SE",
    "Samsung Galaxy Watch 5",
    "Mi Smart Band 7",
    "Noise ColorFit Pro",
    "Logitech MX Master 3",
    "Amazon Basics Wireless Mouse",
    "Dell Wireless Keyboard",
    "HP USB Mouse",
    "Anker Power Bank 10000mAh",
    "Mi Power Bank 20000mAh",
    "Portronics Power Bank",
    "Echo Dot (4th Gen)",
    "Fire TV Stick 4K",
    "Mi LED Smart Bulb",
]

n_users = 300
n_products = len(products)

user_ids = [f"U{i+1}" for i in range(n_users)]
product_ids = [f"P{i+1}" for i in range(n_products)]
product_map = dict(zip(product_ids, products))

rows = []
start_date = datetime(2023, 1, 1)

# Each user rates a random subset of products (so the matrix has some sparsity)
for user in user_ids:
    n_rated = np.random.randint(2, n_products)  # how many products this user rated
    rated_products = random.sample(product_ids, n_rated)

    for pid in rated_products:
        # ratings skew positive a bit, like real reviews tend to
        rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.05, 0.15, 0.35, 0.40])
        days_offset = np.random.randint(0, 365)
        ts = start_date + timedelta(days=int(days_offset))

        rows.append({
            "user_id": user,
            "product_id": pid,
            "product_name": product_map[pid],
            "rating": rating,
            "review_text": f"Sample review text for {product_map[pid]}",
            "timestamp": ts.strftime("%Y-%m-%d")
        })

df = pd.DataFrame(rows)

# sprinkle in a few duplicates and nulls just so the cleaning step in
# preprocessing.py has something to actually do (mirrors real data)
dupes = df.sample(20, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

null_idx = df.sample(10, random_state=2).index
df.loc[null_idx, "rating"] = np.nan

df.to_csv("data/amazon_reviews.csv", index=False)
print(f"Saved {len(df)} rows to data/amazon_reviews.csv")
print(f"Users: {df['user_id'].nunique()}, Products: {df['product_id'].nunique()}")
