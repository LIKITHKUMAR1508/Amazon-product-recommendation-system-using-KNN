# Amazon Product Recommendation System (KNN-based)

A simple item-based recommender: given a product, it suggests similar
products based on how users have rated them, using K-Nearest Neighbors
with cosine similarity.

## Project structure

```
amazon_recommender/
├── data/
│   ├── generate_sample_data.py   # creates a sample dataset (use this if you don't have the real one)
│   ├── amazon_reviews.csv        # raw data (generated)
│   └── cleaned_reviews.csv       # output of preprocessing.py
├── models/
│   ├── knn_model.pkl
│   └── user_item_matrix.pkl
├── eda.py              # Phase 3: exploration + plots
├── preprocessing.py    # Phase 4: cleaning + sparse filtering
├── train_model.py       # Phase 5-7: build matrix + train KNN
├── recommend.py          # Phase 8: recommendation logic
├── evaluate.py          # Phase 9: Precision@K, Recall@K, Hit Rate
├── app.py               # Phase 11: Streamlit app
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Using your own data

This was built and tested with a small **generated sample dataset**
(since the real Amazon Reviews dataset wasn't available here). If you
have the real dataset, just save it as `data/amazon_reviews.csv` with
these columns and skip the generator script:

- `user_id`
- `product_id`
- `product_name`
- `rating`
- `review_text`
- `timestamp`

If you don't have your own data yet, generate the sample set:

```bash
python data/generate_sample_data.py
```

## Run the pipeline

```bash
# 1. Explore the data (optional, saves plots to data/)
python eda.py

# 2. Clean + filter sparse users/products
python preprocessing.py

# 3. Build the user-item matrix and train the KNN model
python train_model.py

# 4. Sanity check the recommendation logic
python recommend.py

# 5. Run evaluation metrics
python evaluate.py

# 6. Launch the app
streamlit run app.py
```

## A note on the sparse-data filter

`preprocessing.py` filters out users with fewer than 10 ratings and
products with fewer than 10 ratings. The sample dataset is small
(300 users x 20 products), so with the default of 10 you'll still get
results, but if you generate a smaller/different sample and end up with
an empty dataframe, just lower `MIN_RATINGS_PER_USER` and
`MIN_RATINGS_PER_PRODUCT` near the top of that file.

## Deployment

Once everything runs locally, this is a standard Streamlit app, so it
deploys the same way to:

- **Streamlit Community Cloud** — push this folder to a GitHub repo,
  connect the repo on share.streamlit.io, set `app.py` as the entry
  point.
- **Render / Railway** — create a new web service from the repo, set
  the start command to:
  ```bash
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0
  ```

Make sure `models/knn_model.pkl` and `models/user_item_matrix.pkl`
are committed (or regenerated on deploy by running `train_model.py`
as a build step) so the app has something to load.

## Honest limitations

- The sample data is randomly generated, so the recommendations and
  evaluation numbers won't mean much on their own — they're there to
  prove the pipeline works end-to-end. Swap in real review data for
  results that actually matter.
- Precision/Recall/Hit Rate in `evaluate.py` use a simplified
  single-held-out-item setup per user. It's good enough for comparing
  before/after changes to the model, but isn't a rigorous benchmark.
