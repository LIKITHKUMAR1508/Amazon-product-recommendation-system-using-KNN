"""
preprocessing.py

Cleans the raw reviews data and filters out users/products that don't
have enough ratings to be useful for the KNN model.

Why filter sparse data?
A user who rated only 1-2 products doesn't tell us much about their
taste, and a product rated by only 1-2 people doesn't have enough
signal to be reliably compared to others. Dropping them keeps the
user-item matrix smaller and the recommendations more meaningful.

Run:
    python preprocessing.py
"""

import pandas as pd

MIN_RATINGS_PER_USER = 10
MIN_RATINGS_PER_PRODUCT = 10

# Note: the sample dataset is small (300 users x 20 products), so with the
# default thresholds above almost everything gets filtered out. Feel free
# to lower these constants when experimenting with the sample data - on a
# real Amazon-scale dataset, 10 is a reasonable starting point.


def load_and_clean(path="data/amazon_reviews.csv"):
    df = pd.read_csv(path)

    print(f"Raw rows: {len(df)}")

    # Drop rows where rating is missing - can't use these for anything
    df = df.dropna(subset=["rating"])

    # Drop exact duplicate rows
    df = df.drop_duplicates()

    print(f"After dropping nulls/duplicates: {len(df)}")
    return df


def filter_sparse(df, min_user=MIN_RATINGS_PER_USER, min_product=MIN_RATINGS_PER_PRODUCT):
    # Keep looping because removing some users can push a product below
    # the threshold, and vice versa. A couple of passes is usually enough.
    while True:
        before = len(df)

        user_counts = df["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_user].index
        df = df[df["user_id"].isin(valid_users)]

        product_counts = df["product_id"].value_counts()
        valid_products = product_counts[product_counts >= min_product].index
        df = df[df["product_id"].isin(valid_products)]

        if len(df) == before:
            break

    print(f"After filtering sparse users/products: {len(df)} rows")
    print(f"Remaining users: {df['user_id'].nunique()}")
    print(f"Remaining products: {df['product_id'].nunique()}")
    return df


if __name__ == "__main__":
    df = load_and_clean()
    df_filtered = filter_sparse(df)

    if df_filtered.empty:
        print("\nWARNING: filtering removed everything. The sample dataset is "
              "too small for the default thresholds - lower MIN_RATINGS_PER_USER "
              "and MIN_RATINGS_PER_PRODUCT in this file, or use a bigger dataset.")

    df_filtered.to_csv("data/cleaned_reviews.csv", index=False)
    print("\nSaved cleaned data to data/cleaned_reviews.csv")
