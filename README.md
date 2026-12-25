# What Is My Old Phone Worth?

**A Linear Regression model that predicts the resale price of a used phone from its brand, age, RAM, storage, condition and whether it has the box and bill.**

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-orange)
![pandas](https://img.shields.io/badge/pandas-data%20prep-150458)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO-NAME/blob/main/WHAT_IS_MY_OLD_PHONE_WORTH_.ipynb)

---

## Overview

I wanted to know what my own old phone is worth. I collected real used-phone listings, turned them into a table, and trained a Linear Regression model to predict the price in rupees.

| | |
|---|---|
| **Data** | 49 used-phone listings, 20 brands |
| **Target** | `price_rs` (price in rupees) |
| **Features** | brand, age_months, ram_gb, storage_gb, condition, has_box, has_bill |
| **Model** | Linear Regression |
| **Split** | 80% train (39 rows) / 20% test (10 rows), `random_state=42` |
| **MAE** | about Rs 10,769 |
| **R²** | -0.573 |

**Honest result:** the model is not good enough to use for pricing a real phone. The reasons are explained in the Limitations section.

## Data

`phones.csv` has one row per listing. I collected the listings myself from [OLX / Cashify / Quikr / Facebook Marketplace: write the ones you used] and skipped incomplete listings.

| Column | Meaning |
|---|---|
| `brand` | Phone brand |
| `age_months` | Age of the phone in months |
| `ram_gb` | RAM in GB |
| `storage_gb` | Storage in GB |
| `condition` | fair / good / like_new |
| `has_box` | yes / no |
| `has_bill` | yes / no |
| `price_rs` | Listed price in rupees (target) |

Price range: Rs 1,510 to Rs 100,500. Median: Rs 4,440. Mean: Rs 9,301.

## How it works

```mermaid
flowchart LR
    A["phones.csv<br/>49 listings"] --> B["Map text to numbers<br/>yes/no to 1/0, condition to 1/2/3"]
    B --> C["Split 80/20<br/>random_state=42"]
    C --> D["One-hot encode brand<br/>Scale number columns"]
    D --> E["Glue all columns together"]
    E --> F["Fit Linear Regression"]
    F --> G["MAE, R² and weights<br/>Predict my own phone"]
```

1. **Map to numbers.** `has_box` and `has_bill` become 1 / 0. `condition` becomes fair = 1, good = 2, like_new = 3.
2. **Split.** 39 rows to train on, 10 rows to test on.
3. **One-hot encode `brand`.** Each brand becomes its own 0/1 column. The first brand (`Ai+`) is dropped and used as the baseline. The encoder uses `handle_unknown='ignore'`, because the brand names had extra spaces and some brands appear only in the test set.
4. **Scale the number columns** (`age_months`, `ram_gb`, `storage_gb`, `condition`) with `StandardScaler`. The scaler and encoder learn only from the training rows.
5. **Glue** the scaled numbers, the encoded brand columns and the two yes/no columns into one table.
6. **Fit** `LinearRegression` on the training rows and predict on the test rows.

## Results

| Metric | Value |
|---|---|
| MAE | Rs 10,769 |
| R² | -0.573 |
| Intercept | Rs 17,820 |

A negative R² means the model does worse than simply guessing the average price. For some cheap phones it even predicted a negative price.

### What the weights say

Number columns are scaled, so their weights are "rupees per one standard deviation".

| Feature | Weight (Rs) |
|---|---|
| `brand_Google` | +35,608 |
| `ram_gb` | +6,619 |
| `storage_gb` | +2,657 |
| `has_box` | +2,648 |
| `age_months` | +1,530 |
| `condition` | -1,678 |
| `has_bill` | -7,250 |
| `brand_iQOO` | -24,256 |
| `brand_OnePlus` | -19,066 |

- **Most important:** `brand_Google` has the biggest weight, which makes sense because Pixel phones are premium. Among the number columns, `ram_gb` is the biggest, and more RAM meaning a higher price also makes sense.
- **Weights that look wrong:** `has_bill` is negative and `age_months` is positive. With only 49 rows and many brands that have just 1 or 2 phones, the model picked up noise.
- **Intercept (Rs 17,820):** the price of the "all zeros" phone. It has average age (about 24 months), average RAM (about 6 GB), average storage (about 147 GB), average condition, no box, no bill, and is from the baseline brand `Ai+`.

### My own phone

| Detail | Value |
|---|---|
| Phone | Samsung, 33 months old, 4 GB RAM, 64 GB storage, good condition, has bill, no box |
| Model's price | Rs 5,183 |
| My own estimate | about Rs 6,600 |

I trust my own estimate more. The model has a large error and very little data, so one prediction can be far off. It is a rough guide, not the final price.

## Limitations

- **Very small data.** 49 rows, and the test set has only 10 phones, so one phone changes the scores a lot.
- **Worse than guessing the average.** Predicting the average training price for every phone would give an MAE of about Rs 8,216, which beats the model's Rs 10,769.
- **Brands with 1 or 2 phones.** Many brands have too few examples. POCO has a single phone, and it landed in the test set, so the encoder had never seen it and treated it as all zeros.
- **Big outlier.** One Google phone is listed at Rs 100,500, while the median price is Rs 4,440. This pulls the Google weight very high.
- **Linear model.** Linear Regression adds up straight-line effects, so it can give negative prices.
- **Brand is too broad.** A cheap Samsung and an expensive Samsung are very different phones.

## Ideas for improvement

- Collect the **phone model** (for example "Galaxy M31" or "Redmi Note 10"). It tells the price level much better than brand.
- Collect many more rows, with several phones per brand.
- Check the outlier prices and try a model that handles them better.
- Compare with a simple "predict the average" baseline every time.

## Repository structure

```text
├── README.md
├── WHAT_IS_MY_OLD_PHONE_WORTH_.ipynb   # data prep, model, weights and written answers
└── phones.csv                          # 49 used-phone listings
```

## Getting started

Open the notebook in Colab with the badge at the top. It reads `/content/phones.csv`, so upload `phones.csv` to the Colab session first and run the cells from top to bottom.

To run it on your own computer, install `pandas` and `scikit-learn`, put `phones.csv` next to the notebook, and change the path in the notebook to `phones.csv`.

## Author

**Sayali Lohokare**
GitHub: [@sayali-lohokare](https://github.com/sayali-lohokare)
