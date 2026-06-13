"""
train_model.py

This is the main "build the recommender" script. It:
  1. Loads the cleaned data
  2. Pivots it into a user-item ratings matrix
  3. Converts that matrix to a sparse format (way more memory efficient)
  4. Fits a KNN model using cosine similarity on the PRODUCT vectors
     (so we can find products that are "similar" based on how users
     rated them)
  5. Saves everything we need for the app: the model, the matrix,
     and a lookup for product names <-> matrix row indices

Run:
    python train_model.py
"""

import pandas as pd
import joblib
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def build_user_item_matrix(df):
    """
    Rows = users, Columns = products, Values = ratings.
    Missing combinations become 0 (pivot_table fills NaN, we fillna(0)).
    """
    matrix = df.pivot_table(
        index="user_id",
        columns="product_name",
        values="rating",
        aggfunc="mean"
    ).fillna(0)

    return matrix


def main():
    df = pd.read_csv("data/cleaned_reviews.csv")

    print("Building user-item matrix...")
    user_item_matrix = build_user_item_matrix(df)
    print(f"Matrix shape (users x products): {user_item_matrix.shape}")

    # We want to recommend PRODUCTS that are similar to each other, so we
    # transpose the matrix -> rows become products, columns become users.
    # Each row is then a "rating vector" describing how all users rated
    # that one product.
    product_user_matrix = user_item_matrix.T

    # Sparse matrix - most cells are 0, no point storing them densely
    sparse_matrix = csr_matrix(product_user_matrix.values)
    print(f"Sparse matrix shape: {sparse_matrix.shape}")

    # n_neighbors=11 because the product itself will always be its own
    # closest neighbor (distance 0) - we ask for one extra so we still
    # have 10 actual recommendations after dropping itself.
    n_neighbors = min(11, sparse_matrix.shape[0])

    print(f"Training KNN model (cosine similarity, n_neighbors={n_neighbors})...")
    knn = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=n_neighbors
    )
    knn.fit(sparse_matrix)

    # Save everything the app needs
    joblib.dump(knn, "models/knn_model.pkl")
    joblib.dump(product_user_matrix, "models/user_item_matrix.pkl")  # actually product-user, but keeping the requested filename

    print("\nSaved:")
    print("  models/knn_model.pkl")
    print("  models/user_item_matrix.pkl")
    print("\nDone. Product names available for recommendations:")
    for name in product_user_matrix.index:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
