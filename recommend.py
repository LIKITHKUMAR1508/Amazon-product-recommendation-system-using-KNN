"""
recommend.py

The actual "give me recommendations" logic, kept separate from the
Streamlit app so it can be tested/reused on its own (e.g. from
evaluate.py).

Usage:
    from recommend import recommend_products
    recommend_products("Apple AirPods Pro")
"""

import joblib

knn_model = joblib.load("models/knn_model.pkl")
product_user_matrix = joblib.load("models/user_item_matrix.pkl")

product_names = list(product_user_matrix.index)


def recommend_products(product_name, top_n=5):
    """
    Given a product name, return the top_n most similar products
    along with a similarity score (1 - cosine distance, so higher = more similar).
    """
    if product_name not in product_names:
        return []

    product_idx = product_names.index(product_name)
    product_vector = product_user_matrix.iloc[product_idx, :].values.reshape(1, -1)

    distances, indices = knn_model.kneighbors(product_vector, n_neighbors=top_n + 1)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        name = product_names[idx]
        if name == product_name:
            continue  # skip the product itself
        similarity = 1 - dist
        results.append((name, round(similarity, 3)))

    return results[:top_n]


if __name__ == "__main__":
    # quick manual check
    sample_product = product_names[0]
    print(f"Recommendations for: {sample_product}\n")
    for name, score in recommend_products(sample_product):
        print(f"  {name}  (similarity: {score})")
