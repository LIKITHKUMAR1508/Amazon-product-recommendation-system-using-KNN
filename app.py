"""
app.py

Streamlit front-end for the recommender. Pick a product from the
dropdown, hit the button, get a list of similar products with their
similarity scores.

Run locally:
    streamlit run app.py
"""

import streamlit as st
from recommend import recommend_products, product_names

st.set_page_config(page_title="Amazon Product Recommender", page_icon="🛒")

st.title("🛒 Amazon Product Recommendation System")
st.write(
    "Pick a product below and we'll suggest similar products based on "
    "how other users have rated them (KNN + cosine similarity)."
)

selected_product = st.selectbox("Select a product:", product_names)

top_n = st.slider("Number of recommendations", min_value=1, max_value=10, value=5)

if st.button("Get Recommendations"):
    recommendations = recommend_products(selected_product, top_n=top_n)

    if not recommendations:
        st.warning("No recommendations found for this product.")
    else:
        st.subheader(f"Because you're interested in: {selected_product}")
        for i, (name, score) in enumerate(recommendations, start=1):
            st.write(f"**{i}. {name}**  —  similarity score: `{score}`")

st.markdown("---")
st.caption(
    "This demo runs on a small sample dataset generated for testing. "
    "Swap in the real Amazon reviews dataset and re-run train_model.py "
    "for meaningful results."
)
