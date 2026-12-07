# NYC Airbnb Listings: Clustering, Anomaly Detection, and Similarity

An unsupervised-learning analysis of the 2019 New York City Airbnb dataset. The project groups listings into market segments, flags unusual listings, compares two similarity measures, and examines how large commercial hosts differ from small ones.

## Questions

1. What groups of listings show up when I compare price, minimum nights, availability, and distance from the center?
2. Which listings look unusual, and are the $10,000 prices and 999+ night stays real or placeholders?
3. Which listings are most alike, and is it because of where they are or what they offer?
4. Do hosts with lots of listings, like Sonder, act differently from hosts with one or two?

## Data

- **Source:** `AB_NYC_2019.csv` (Airbnb NYC listings, 2019). The file is included in this repo.
- **Size:** 48,895 listings, 16 columns, 37,457 unique hosts, 221 neighborhoods.
- **Cleaning:**
  - Dropped 11 listings with a `$0` price (48,884 remain).
  - Filled missing `reviews_per_month` with 0 (these are the 10,052 listings with no reviews).
  - Log-transformed `price` and `minimum_nights` because both are heavily skewed (price max $10,000; minimum nights max 1,250).
  - Standardized all features before modeling.

### Features used

| Feature | Notes |
|---|---|
| `log_price` | `log1p(price)` |
| `log_min_nights` | `log1p(minimum_nights)` |
| `reviews_per_month` | |
| `calculated_host_listings_count` | How many listings the host has |
| `availability_365` | Days available per year |
| `dist_center_km` | Approximate distance to central Manhattan (40.758, -73.9855), computed from latitude/longitude |

## Methods

- **K-means clustering** (k = 3 to 6 compared by silhouette score; k = 4 chosen).
- **Isolation Forest** (`contamination = 0.01`), run twice: with and without the host listing count.
- **Nearest neighbors** using Euclidean and cosine distance.

## Results

### 1. Four listing segments

Silhouette scores for k = 3, 4, 5, 6 were 0.257, 0.272, 0.220, 0.240, so k = 4 was used.

![Cluster profile table](cluster_profile_table.png)

| Cluster | Listings | Avg price | Min nights | Host listings | Availability | Distance |
|---|---|---|---|---|---|---|
| Long-stay | 6,385 | $188 | 33.5 | 17.1 | 216 days | 5.5 km |
| Active, outer boroughs | 15,181 | $128 | 2.1 | 2.6 | 214 days | 9.6 km |
| Typical individual hosts | 26,759 | $156 | 3.2 | 1.5 | 27 days | 6.1 km |
| Commercial (Sonder, Blueground) | 559 | $274 | 21.2 | 287.6 | 282 days | 3.8 km |

The commercial cluster is 100% Manhattan and 99% entire homes, and consists of exactly two hosts: Sonder (327 listings) and Blueground (232 listings). The "active, outer boroughs" cluster has the most reviews per month (2.5), sits farthest from the center (9.6 km), and is the only cluster where Brooklyn, not Manhattan, is the largest borough. It also has the largest share of Queens, Bronx, and Staten Island listings.

### 2. Unusual listings

Isolation Forest flagged 489 listings (1%). With host listing count included, the flagged set is dominated by commercial hosts: 327 Sonder and 135 Blueground listings.

![Isolation Forest comparison](isolation_forest_comparison.png)

| Extreme listings | With host count | Without host count |
|---|---|---|
| Priced $9,999+ (6 listings) | 0 flagged | 2 flagged |
| 999+ minimum nights (5 listings) | 0 flagged | 3 flagged |

Takeaways:

- With host listing count included, the flagged set is almost entirely Sonder and Blueground (462 of 489), and none of the extreme prices or stay lengths are flagged. This suggests host listing count is driving the anomaly scores, though the notebook does not isolate that directly.
- Without it, the most frequent flagged host names are Alex, Stat, Michael, Lakshmee, and David, and more of the extreme values show up. These are only the top names, so they do not show whether the full flagged set is mostly small hosts.
- The data alone cannot confirm whether the $10,000 prices and 999+ night stays are real. Several look like placeholders or entry errors (for example, a $10,000 private room in Astoria with a 100-night minimum, or a $79 listing with a 999-night minimum), but this is a judgment from the listing details, not something verified.

### 3. Most similar listings

Nearest neighbors for a sample listing (a Brooklyn private room, $149, available 365 days, 12.3 km from center) were similar in price, availability, and distance from center, but spread across Brooklyn, the Bronx, and Queens. In this feature space, similarity follows how far a listing is from the center and what it offers (price, availability), not the borough label. This is a single example listing, and borough is not one of the features, so treat it as an illustration rather than a general result.

Euclidean and cosine distance agree only partly: across 500 randomly sampled listings, they shared an average of 3.19 of 5 nearest neighbors.

### 4. Large hosts versus small hosts

Yes, at the extreme. The commercial cluster (Sonder, Blueground) lists at higher prices (about $274 average), keeps listings available most of the year (282 days), and sits closer to the center (3.8 km). Small hosts are not uniform: the largest cluster of 1 to 2 listing hosts has low availability (27 days on average), while the active outer-borough cluster (2.6 listings on average) has 214 days. Across all listings, host listing count and availability are only weakly correlated (0.23).

**Caveat:** because `calculated_host_listings_count` is a clustering and anomaly feature, the separation of Sonder and Blueground is partly built in. The anomaly comparison above is the check for how much that feature drives the results.

## Repository contents

| File | Description |
|---|---|
| `Untitled.ipynb` | Main analysis notebook (cleaning, EDA, clustering, anomaly detection, nearest neighbors) |
| `Linear_Regression.ipynb` | Separate regression notebook |
| `AB_NYC_2019.csv` | Original 2019 NYC Airbnb dataset (48,895 rows, 16 columns) |
| `prepared_airbnb.csv` | Cleaned dataset with raw and scaled features (48,884 rows, 15 columns) |
| `cluster_profile_table.png` | Cluster summary table |
| `isolation_forest_comparison.png` | Anomaly detection with vs. without host listing count |

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

Point the data-loading cell at `AB_NYC_2019.csv` in this repo (use a relative path, such as `AB_NYC_2019.csv`, if the file sits next to the notebook). K-means and Isolation Forest use `random_state=42`, so results should reproduce.

## Limitations

- The data is a 2019 snapshot and may not reflect the current market.
- `dist_center_km` is a flat-earth approximation to a single central point, not a travel distance.
- Cluster separation is weak (best silhouette 0.272), so segment boundaries are soft.
- Anomaly labels depend on the chosen features and the 1% contamination setting.
