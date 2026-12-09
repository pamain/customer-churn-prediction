# Customer Churn Prediction for an Online Retailer

Author: Maina Macharia

## Business question

Which customers who bought recently are likely to stop buying in the next 90 days, and how should a retailer decide whom to target with a retention offer?

## Summary

* Built a leakage safe churn model on the Online Retail II transaction data (December 2009 to December 2011).
* Defined churn as no purchase in the 90 days after a cutoff date of 9 September 2011.
* Trained and compared logistic regression, random forest and gradient boosting. All three reached an AUC of about 0.77 on unseen customers, against 0.50 for a baseline that always guesses the majority class.
* Chose logistic regression as the final model because it performs the same as the more complex models and every coefficient can be explained.
* Showed that the best decision threshold depends on the cost of a retention offer, not on the model alone.

## Data

The source is the Online Retail II dataset from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/502/online+retail+ii

It contains 1,067,371 invoice level transactions from a UK based online retailer between 1 December 2009 and 9 December 2011. The company mainly sells all occasion gift ware, and many of its customers are wholesalers. The dataset is licensed under CC BY 4.0.

Citation: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

After cleaning (cancelled orders, missing customer IDs, and invalid quantities and prices removed), the working file has 779,425 rows and 5,878 customers. The cleaned file is about 75 MB, so it is not stored in this repository.

## Approach

### 1. Time split to prevent leakage

* **Observation window:** all purchases before 9 September 2011. Every feature is built only from this window.
* **Prediction window:** the 90 days from 9 September 2011 to 8 December 2011. A customer is labeled churned (1) if they made no purchase in this window, and retained (0) if they did.

Because the model never sees the prediction window when computing features, it predicts the future instead of describing the past.

### 2. Who is included

Only customers who bought at least once in the 365 days before the cutoff are included, which gives 4,324 customers. With every customer included, the churn rate was 56.8%, mostly because many customers had bought once in 2009 or 2010 and were long gone. That would have made the problem easy for the wrong reasons. Restricting to recently active customers gives a realistic, nearly balanced target: 2,144 churned (49.6%) and 2,180 retained.

### 3. Features (16)

| Group | Features |
|---|---|
| Recency and tenure | recency_days, tenure_days |
| Value and size | frequency, monetary_total, avg_order_value, avg_items_per_order, unique_products, avg_unit_price |
| Rhythm | avg_days_between_orders, single_order_flag |
| Recent behavior | orders_last_90d, spend_last_90d, orders_last_180d, spend_last_180d, order_trend |
| Country | is_uk |

Several features have extreme values caused by wholesale customers (for example, a maximum total spend of 456,780 against a median of 984). I kept these customers and applied a log transform for logistic regression. Tree models use the raw values.

### 4. Train and test split

An 80/20 stratified split: 3,459 training customers and 865 test customers, with a churn rate of 49.6% in both. The test set was used only for final scoring.

## Results

| Model | CV AUC | Test AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Majority class baseline | 0.500 | 0.500 | 0.504 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.761 | 0.768 | 0.698 | 0.687 | 0.720 | 0.703 |
| Random forest | 0.763 | 0.763 | 0.702 | 0.695 | 0.711 | 0.703 |
| Gradient boosting | 0.763 | 0.769 | 0.682 | 0.673 | 0.697 | 0.685 |

The three models are effectively tied, and cross validation AUC matches test AUC closely, so there is no sign of overfitting.

![ROC curves for the three models on the test set](images/roc_curves.png)

## What drives churn

Random forest importance ranks recency_days (0.109), monetary_total (0.104) and avg_days_between_orders (0.097) highest, and importance is spread across many features instead of resting on one. Country (0.002) adds almost nothing.

The direction of the effect is clearest in plain churn rates:

| Days since last order | Churn rate |
|---|---|
| 0 to 30 | 24.9% |
| 31 to 90 | 37.3% |
| 91 to 180 | 54.7% |
| 181 to 364 | 69.5% |

![Churn rate by days since last order](images/churn_by_recency.png)

| Number of orders | Churn rate |
|---|---|
| 1 | 72.9% |
| 2 to 3 | 59.9% |
| 4 to 7 | 46.9% |
| 8 or more | 18.7% |

![Churn rate by number of orders](images/churn_by_frequency.png)

On average, customers who churned had been away for 184 days against 103 for retained customers, had placed 3.6 orders against 9.6, and had made 0.4 orders in the last 90 days against 1.4.

## Choosing a decision threshold

The default rule of flagging customers with a churn probability of 0.5 or higher is not always best. I compared thresholds by estimated net value, using the median 90 day spend of retained customers (556.8) as the value of keeping a customer. Two inputs are illustrative assumptions: the offer cost and the share of churners an offer actually saves (20%).

**Scenario A, offer costs 20.** The break even probability is 0.18, so flagging widely pays off. A threshold of 0.2 flags 730 customers, reaches 421 real churners, and gives a net value of 32,283, compared with 25,410 at the default 0.5.

**Scenario B, offer costs 100.** The break even probability rises to 0.90, and every threshold tested loses money (from -26,117 at 0.2 to -2,816 at 0.7). A blanket campaign is not justified, and the retailer would need a cheaper offer or a much narrower target group.

The model ranks customers by risk. The business cost decides where to draw the line.

## Limitations

* A single cutoff date was used. A stronger design would repeat the exercise over several cutoffs to test stability over time.
* Cancelled orders were removed during cleaning, so there is no returns feature.
* The offer cost and save rate are assumptions for illustration, not measured values. A real campaign would need an experiment to estimate them.
* An AUC of about 0.77 is useful for ranking but far from perfect. The model should support decisions, not replace judgment.
* The data comes from one retailer over two years, with many wholesale customers, so results may not transfer to other businesses.

## Possible next steps

* Tune the tree models and compare with permutation importance or SHAP.
* Repeat the analysis with rolling cutoff dates.
* Add a simple Streamlit app that scores a customer from their features.

## How to reproduce

1. Download the raw dataset from the UCI link in the Data section, apply the cleaning steps described there, and save the result as `cleaned_online_retail.csv` in the project folder. The engineered table used for modeling, `churn_features.csv`, is included in this repository.
2. Run the notebook from top to bottom. All steps use `random_state=42`.
3. The final model is saved as `churn_model.joblib`. To load it in a new session, first define the `skewed` list and the `log_transform` function from the notebook, because the saved pipeline depends on them.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, joblib
