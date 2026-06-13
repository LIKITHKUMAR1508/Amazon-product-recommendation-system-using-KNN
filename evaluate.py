"""
evaluate.py

Basic offline evaluation of the recommender using Precision@K, Recall@K,
and Hit Rate.

How this works (simplified, item-based approach):
For each user, we hold out one product they rated highly (their "test
item"). We then take ANOTHER product they liked, ask the model for its
top-K similar products, and check whether the held-out item shows up
in those recommendations.

This isn't a perfect academic setup, but it's a practical, easy-to-read
way to sanity check that the model is doing something reasonable.

Run:
    python evaluate.py
"""

import pandas as pd
from recommend import recommend_products

K = 5
LIKED_THRESHOLD = 4  # treat ratings >= 4 as "liked"


def evaluate():
    df = pd.read_csv("data/cleaned_reviews.csv")

    precisions = []
    recalls = []
    hits = 0
    total_users_tested = 0

    for user_id, group in df.groupby("user_id"):
        liked = group[group["rating"] >= LIKED_THRESHOLD]["product_name"].tolist()

        if len(liked) < 2:
            continue  # need at least 2 liked items: one to query, one to hold out

        # hold out the last liked item as the "ground truth"
        held_out = liked[-1]
        seed_product = liked[0]

        recommendations = recommend_products(seed_product, top_n=K)
        recommended_names = [name for name, _ in recommendations]

        if not recommended_names:
            continue

        total_users_tested += 1

        # precision/recall here are computed against a single relevant item,
        # which keeps things simple but is obviously a small sample size
        relevant_found = 1 if held_out in recommended_names else 0

        precisions.append(relevant_found / len(recommended_names))
        recalls.append(relevant_found / 1)  # only 1 relevant item per user in this setup

        if relevant_found:
            hits += 1

    if total_users_tested == 0:
        print("Not enough data to evaluate (need users with >= 2 highly-rated products).")
        return

    avg_precision = sum(precisions) / len(precisions)
    avg_recall = sum(recalls) / len(recalls)
    hit_rate = hits / total_users_tested

    print(f"Evaluated on {total_users_tested} users")
    print(f"Precision@{K}: {avg_precision:.3f}")
    print(f"Recall@{K}:    {avg_recall:.3f}")
    print(f"Hit Rate:      {hit_rate:.3f}")
    print("\nNote: with the small/random sample dataset these numbers won't")
    print("look great - they're mainly useful for comparing model changes")
    print("once you swap in a real, larger dataset.")


if __name__ == "__main__":
    evaluate()
