"""
eda.py

Quick look at the raw data before we touch anything - basic stats,
top users/products, rating distribution, and a couple of plots.

Run this from the project root:
    python eda.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/amazon_reviews.csv")

print("=" * 50)
print("BASIC INFO")
print("=" * 50)
print(f"Total rows           : {len(df)}")
print(f"Unique users         : {df['user_id'].nunique()}")
print(f"Unique products      : {df['product_id'].nunique()}")
print(f"Total ratings given  : {df['rating'].notna().sum()}")
print(f"Missing values       :\n{df.isnull().sum()}")
print(f"Duplicate rows       : {df.duplicated().sum()}")

# --- User analysis ---
print("\n" + "=" * 50)
print("TOP 10 MOST ACTIVE USERS")
print("=" * 50)
top_users = df['user_id'].value_counts().head(10)
print(top_users)

avg_rating_per_user = df.groupby('user_id')['rating'].mean()
print("\nAverage rating per user (sample):")
print(avg_rating_per_user.head())

# --- Product analysis ---
print("\n" + "=" * 50)
print("MOST RATED PRODUCTS")
print("=" * 50)
most_rated = df['product_name'].value_counts().head(10)
print(most_rated)

print("\n" + "=" * 50)
print("HIGHEST RATED PRODUCTS (avg rating, min 10 reviews)")
print("=" * 50)
avg_ratings = df.groupby('product_name')['rating'].agg(['mean', 'count'])
avg_ratings = avg_ratings[avg_ratings['count'] >= 10].sort_values('mean', ascending=False)
print(avg_ratings.head(10))

# --- Rating distribution ---
print("\n" + "=" * 50)
print("RATING DISTRIBUTION")
print("=" * 50)
print(df['rating'].value_counts().sort_index())

# --- Plots ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Histogram of ratings
df['rating'].dropna().plot(kind='hist', bins=5, ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title("Distribution of Ratings")
axes[0].set_xlabel("Rating")

# Bar chart of top products
most_rated.plot(kind='bar', ax=axes[1], color='coral')
axes[1].set_title("Most Rated Products")
axes[1].tick_params(axis='x', rotation=75)

plt.tight_layout()
plt.savefig("data/eda_plots.png", dpi=120)
print("\nSaved plots to data/eda_plots.png")

# A simple heatmap of ratings for a handful of users/products
sample_pivot = df.pivot_table(index='user_id', columns='product_name', values='rating', aggfunc='mean')
plt.figure(figsize=(12, 6))
sns.heatmap(sample_pivot.iloc[:15], cmap="YlGnBu", cbar_kws={'label': 'Rating'})
plt.title("Sample User-Product Rating Heatmap (first 15 users)")
plt.tight_layout()
plt.savefig("data/heatmap.png", dpi=120)
print("Saved heatmap to data/heatmap.png")
