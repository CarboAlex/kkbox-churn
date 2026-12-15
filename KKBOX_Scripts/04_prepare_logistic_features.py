
# TODO
### Add the customers' listening behaviour variables (user_logs).
### Once the listening behaviour variables are added, the exploration, the handling of missing data and the redundancy checks will have to be redone.



# |-------------------------------------------------------------------------------------------
# | Data directory
# |-------------------------------------------------------------------------------------------
import os
if os.path.isdir("KKBOX_Scripts"):   # console started in the project folder: move into the scripts folder
    os.chdir("KKBOX_Scripts")

from config import DATA_DIR as data_dir


# |-------------------------------------------------------------------------------------------
# | Libraries
# |-------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from datetime import date
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association
import patsy
import json

# |-------------------------------------------------------------------------------------------
# | Functions
# |-------------------------------------------------------------------------------------------

# Function to check the linearity of a continuous variable on the logit scale
def test_linearity(data, pred_var, resp_var="is_churn", n_deciles=10):
    data = data[[resp_var, pred_var]].copy()

    # Split the variable into deciles
    data["groups"] = pd.qcut(data[pred_var], q=n_deciles, duplicates="drop")

    # Compute the churn rate and the mean of the variable for each decile
    grouped = data.groupby("groups", observed=True).agg(
        churn_rate = (resp_var, "mean"),
        mean_pred_var = (pred_var, "mean")
        )

    # Compute the logit of the churn rate
    grouped['logit'] = np.log(grouped["churn_rate"] / (1 - grouped["churn_rate"]))

    # Plot
    fig, ax = plt.subplots()
    ax.plot(grouped["mean_pred_var"], grouped["logit"], marker="o")
    ax.set_xlabel(f"{pred_var} (mean of each decile)")
    ax.set_ylabel("Empirical logit of churn")
    plt.show()


# Function to compute the generalized VIF (GVIF; Fox and Monette, 1992) of each variable.
# Variables modelled with a spline are represented by their original value.
def compute_gvif(data, linear_vars, spline_vars, binary_vars, categorical_vars):
    terms = linear_vars + spline_vars + binary_vars + [f"C({v})" for v in categorical_vars]

    # Model matrix and columns associated with each variable
    X = patsy.dmatrix(" + ".join(terms), data, return_type="dataframe")
    term_slices = X.design_info.term_name_slices
    X = X.drop(columns="Intercept")

    # GVIF = det(R11) * det(R22) / det(R), where R is the correlation matrix of the columns,
    # R11 that of the variable's columns and R22 that of all the other columns
    R = np.corrcoef(X.values, rowvar=False)
    det_R = np.linalg.det(R)

    rows = []
    for term, cols in term_slices.items():
        if term == "Intercept":
            continue
        idx     = np.arange(cols.start - 1, cols.stop - 1)   # -1: the intercept was removed
        others  = np.setdiff1d(np.arange(R.shape[0]), idx)
        gvif    = np.linalg.det(R[np.ix_(idx, idx)]) * np.linalg.det(R[np.ix_(others, others)]) / det_R
        df_term = len(idx)
        rows.append({"variable": term, "df": df_term, "GVIF": gvif,
                     "GVIF_adj": gvif ** (1 / (2 * df_term))})

    return pd.DataFrame(rows).sort_values("GVIF_adj", ascending=False)


# |-------------------------------------------------------------------------------------------
# | Import data
# |-------------------------------------------------------------------------------------------

df = pd.read_parquet(data_dir / "features_train.parquet")
df.head()


# |-------------------------------------------------------------------------------------------
# | Split the dataset into a training set (80%) and a validation set (20%)
# |-------------------------------------------------------------------------------------------
# Split stratified on is_churn: the churn proportion is the same in both sets as in the full
# dataset, so that they remain representative.

df_train, df_valid = train_test_split(
    df, test_size=0.2, stratify=df["is_churn"], random_state=42
)

# Checks
len(df_train) / len(df)                                       # expected: ~0.8
len(df_train.loc[df_train["is_churn"] == 1]) / len(df_train)  # expected: ~0.0887
len(df_valid.loc[df_valid["is_churn"] == 1]) / len(df_valid)  # expected: ~0.0887


# |-------------------------------------------------------------------------------------------
# | Explore variables on training set
# |-------------------------------------------------------------------------------------------

# ---------- Checklist ----------
#   - Independence of observations: met, each row is a different customer.
#   - Data quality and extreme values: checked below for each variable.
#   - Linearity on the logit scale (continuous variables): checked below for each continuous variable.
#   - Sample size and class balance: 774748 customers in training, 8.9 % of whom churn
#     (~68800 churners), which is more than enough to estimate a model with a few dozen
#     parameters.
#   - No severe multicollinearity: checked with the GVIF at the end, for all retained variables.

# ---------- Decision rules (form of the variables) ----------
# Form given to a variable according to its relationship with the logit of churn:
#   1. Straight-line relationship: the variable as is.
#   2. Regular curve that levels off: log1p.
#   3. Irregular shape, truly continuous variable: a spline (e.g. cumulative_days).
#   4. Variable with only a few distinct values: categories (already nearly categorical,
#      so no loss of information).
# Rare values of a variable (counts too small for a reliable churn rate) are capped
# or grouped into a final category.

# ---------- city (categorical) ----------

# Counts per city
fig, ax = plt.subplots()
df_train["city"].value_counts().plot(kind="bar", ax=ax)
plt.show()
# Observation: some cities are much more frequent than others (perhaps the largest
#              cities).

# Churn rate per city
df_train.groupby("city").agg(
    churn_rate = ("is_churn", "mean"),
    n_churn = ("is_churn", "size")
)
# Observation: the churn rate is 2 to 2.7 times higher in cities 3 to 22 (10 % to 14 %) than
#              among customers with no city ("missing", 5.2 %). City 1, by far the most frequent
#              (n = 353088), has a low rate (6.3 %), close to that of customers with no city.

# Chi-square test and effect size
city_table = pd.crosstab(index=df_train["city"], columns=df_train["is_churn"])
chi2_contingency(city_table)                         # p = 0
association(city_table.astype(int), method="cramer") # Cramér's V = 0.114

# Decision: variable retained (weak but present effect). Cities with fewer than 1000 customers, whose
#           churn rate is similar to the others, are grouped into the "other" category.

# Grouping of rare cities (the list is built on the training set; any city not in
# the list, rare or never seen, becomes "other")
frequent_cities = df_train["city"].value_counts()
frequent_cities = frequent_cities[frequent_cities >= 1000].index

def group_rare_cities(x):
    return x.where(x.isin(frequent_cities), "other")

df_train["city"] = group_rare_cities(df_train["city"])
df_valid["city"] = group_rare_cities(df_valid["city"])


# ---------- gender_missing (binary) ----------

# Churn rate depending on whether gender is missing or not
df_train.groupby("gender_missing").agg(
    churn_rate = ("is_churn", "mean"),
    n_churn = ("is_churn", "size")
)
# Observation: the churn rate is about 2 times higher when gender is known (12.8 %,
#              n = 310445) than when it is missing (6.2 %, n = 464303).

# Chi-square test and effect size
gender_missing_table = pd.crosstab(index=df_train["gender_missing"], columns=df_train["is_churn"])
chi2_contingency(gender_missing_table)                         # p = 0
association(gender_missing_table.astype(int), method="cramer") # Cramér's V = 0.113

# Decision: variable retained as is (binary; weak but present effect).


# ---------- registered_via (categorical) ----------

# Counts per registration method
fig, ax = plt.subplots()
df_train["registered_via"].value_counts().plot(kind="bar", ax=ax);
plt.show()
# Observation: some registration methods are much more frequent than others (method 7
#              accounts for nearly half of the customers).

# Churn rate per registration method
df_train.groupby("registered_via").agg(
    churn_rate = ("is_churn", "mean"),
    n_churn = ("is_churn", "size")
)
# Observation: the churn rate ranges from about 4.5 % (method 7) to 22.7 % (method 4), a difference
#              of about 5 times. Every category has more than 2700 customers.

# Chi-square test and effect size
registered_via_table = pd.crosstab(index=df_train["registered_via"], columns=df_train["is_churn"])
chi2_contingency(registered_via_table)                         # p = 0
association(registered_via_table.astype(int), method="cramer") # Cramér's V = 0.198

# Decision: variable retained as is (categorical; weak to moderate effect).


# ---------- cumulative_days (continuous → capped, spline) ----------

# Data quality and extreme values
fig, ax = plt.subplots()
ax.hist(df_train["cumulative_days"], bins=50, color='steelblue', edgecolor='black', alpha=0.8)
plt.show()
df_train["cumulative_days"].min()   # 0
df_train["cumulative_days"].max()   # 2791
# Observation: there are extreme values. Given that the minimum and maximum dates are
#              2015-01-01 and 2017-03-31 respectively, cumulative_days cannot exceed 820:
#              values above 820 are therefore set to 820.
CUMULATIVE_DAYS_CAP = (date(2017, 3, 31) - date(2015, 1, 1)).days
df_train["cumulative_days"] = df_train["cumulative_days"].clip(upper=CUMULATIVE_DAYS_CAP)
df_valid["cumulative_days"] = df_valid["cumulative_days"].clip(upper=CUMULATIVE_DAYS_CAP)

fig, ax = plt.subplots()
ax.hist(df_train["cumulative_days"], bins=50, color='steelblue', edgecolor='black', alpha=0.8)
plt.show()

# Linearity on the logit scale (with 10, 20 and 50 groups, to check that the shape does not depend
# on the binning)
test_linearity(data = df_train, resp_var = "is_churn", pred_var = "cumulative_days", n_deciles = 10)
test_linearity(data = df_train, resp_var = "is_churn", pred_var = "cumulative_days", n_deciles = 20)
test_linearity(data = df_train, resp_var = "is_churn", pred_var = "cumulative_days", n_deciles = 50)
# Observation: general downward trend, with strong oscillations, whatever the binning.

# Decision: the relationship is not linear and does not form a curve that levels off; a spline will
#           be used for this variable.


# ---------- median_plan_days (continuous → 3 categories) ----------

# Data quality and extreme values
fig, ax = plt.subplots()
ax.hist(df_train["median_plan_days"], bins=50, color='steelblue', edgecolor='black', alpha=0.8)
plt.show()
df_train["median_plan_days"].min()   # 1
df_train["median_plan_days"].max()   # 450
df_train.value_counts("median_plan_days")
# Observation: the vast majority of customers have median_plan_days = 30 (n = 757176, i.e. ~97.7 %): very
#              little variability. To avoid a leverage effect caused by a few high values
#              (e.g. 410), the variable is transformed into 3 categories.

sorted(df_train["median_plan_days"].unique())
# Observation: a few values very close to 30 (between 28 and 31) most likely also correspond
#              to 1 month. The groups are therefore:
#   - short   : less than 28 days;
#   - monthly : 28 to 31 days;
#   - long    : more than 31 days.
def plan_days_category(x):
    category = pd.Series(pd.NA, index=x.index, dtype="object")
    category[x < 28]                = "short"
    category[(x >= 28) & (x <= 31)] = "monthly"
    category[x > 31]                = "long"
    return category

df_train["median_plan_days"] = plan_days_category(x = df_train["median_plan_days"])
df_valid["median_plan_days"] = plan_days_category(x = df_valid["median_plan_days"])

# Churn rate per category
df_train.groupby("median_plan_days").agg(
    churn_rate = ("is_churn", "mean"),
    n = ("is_churn", "size")
)
# Observation: short 54.5 % (n = 1370), monthly 7.3 % (n = 757579), long 80.4 % (n = 15797).

# Chi-square test and effect size
median_plan_days_table = pd.crosstab(df_train["median_plan_days"], df_train["is_churn"])
chi2_contingency(median_plan_days_table)                           # p = 0
association(median_plan_days_table.astype(int), method="cramer")   # Cramér's V = 0.369
# Benchmarks for Cramér's V: ~0.1 = weak, ~0.3 = moderate, ~0.5 = strong.

# Decision: variable retained as 3 categories. The association is moderate to strong, and the churn rate
#           is 7 times (short) to 11 times (long) higher than for monthly.


# ---------- prop_auto_renew (continuous → 3 categories) ----------

# Data quality and extreme values
fig, ax = plt.subplots()
ax.hist(df_train["prop_auto_renew"], bins=50, color='steelblue', edgecolor='black', alpha=0.8)
plt.show()
df_train["prop_auto_renew"].min()   # 0
df_train["prop_auto_renew"].max()   # 1
df_train.value_counts("prop_auto_renew")
# Observation: there seem to be 3 groups:
#   - 0: customers who never have automatic renewal (n = 80693);
#   - between 0 and 1 (exclusive): customers who sometimes have automatic renewal;
#   - 1: customers who always have automatic renewal (n = 627042).

len(df_train.loc[(df_train["prop_auto_renew"] != 1) & (df_train["prop_auto_renew"] != 0)])
# Observation: although there visually seem to be few customers between 0 and 1, there are 67013: enough
#              for the churn rate of a category made of these customers to be stable.

# Churn rate per group of values
bins = pd.cut(df_train["prop_auto_renew"], bins=[-0.01, 0, 0.5, 0.8, 0.99, 1])
prop_groups = df_train.groupby(bins, observed=True)["is_churn"].agg(["count", "mean"])
fig, ax = plt.subplots()
ax.plot(range(len(prop_groups)), prop_groups["mean"], marker="o")
ax.set_xticks(range(len(prop_groups)))
ax.set_xticklabels([str(interval) for interval in prop_groups.index])
ax.set(xlabel="prop_auto_renew (groups)", ylabel="Churn rate")
plt.show()
# Observation: there are indeed 3 groups:
#   - NEVER automatic renewal: ~41 % churn;
#   - SOMETIMES: ~15 % churn, with no trend across the intermediate values;
#   - ALWAYS: ~5 % churn.

# Decision: variable transformed into 3 categories (never, sometimes, always), since the relationship
#           with churn is step-shaped.
def prop_auto_renew_category(x):
    category = pd.Series(pd.NA, index=x.index, dtype="object")
    category[x == 0]            = "never"
    category[(x > 0) & (x < 1)] = "sometimes"
    category[x == 1]            = "always"
    return category

df_train["prop_auto_renew"] = prop_auto_renew_category(x = df_train["prop_auto_renew"])
df_valid["prop_auto_renew"] = prop_auto_renew_category(x = df_valid["prop_auto_renew"])


# ---------- n_cancels (count → linear, capped at 3) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["n_cancels"], bins=len(df_train["n_cancels"].unique()))
plt.show()
# Observation: the vast majority of customers have no cancellation (n = 613674), many have
#              1 (n = 129540), some have 2 (n = 25732) and very few have more.

# Churn rate per number of cancellations
df_train.groupby("n_cancels").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: the churn rate increases with n_cancels (8.4 % at 0, 9.8 % at 1, 14.1 % at 2, 17.4 % at 3):
#              the more often a customer cancels, the more likely they are to leave the service. This trend
#              levels off around 3 or 4 cancellations. Beyond 5 or 6 cancellations, the counts are too
#              small (n < 60) for the churn rates to be reliable.

# Proportion of customers above the cap
len(df_train.loc[df_train["n_cancels"] >= 3]) / len(df_train)   # 0.0075 (0.75 % of customers)

# Decision: variable retained as numeric, capped at 3 (the value 3 means "3 cancellations or
#           more"), since the relationship levels off and high values are rare and unstable.
N_CANCELS_CAP = 3
df_train["n_cancels"] = df_train["n_cancels"].clip(upper=N_CANCELS_CAP)
df_valid["n_cancels"] = df_valid["n_cancels"].clip(upper=N_CANCELS_CAP)

# Check: is the logit of the churn rate roughly linear from 0 to 3?
n_cancels_rates = df_train.groupby("n_cancels")["is_churn"].mean()
np.log(n_cancels_rates / (1 - n_cancels_rates))   # -2.39, -2.22, -1.80, -1.56
# Observation: steady increase of about +0.28 per cancellation on average; roughly linear relationship.


# ---------- n_free_plans (count → 4 categories) ----------

# Distribution and churn rate per number of free plans
df_train.groupby("n_free_plans")["is_churn"].agg(["mean", "size"]).loc[:15]
fig, ax = plt.subplots()
df_train.groupby("n_free_plans")["is_churn"].mean().loc[:15].plot(marker="o", ax=ax);
plt.show()
# Observation: the vast majority of customers have never had a free plan (n = 742461, ~95.8 %).
#              29202 have had 1, 2327 have had 2, and 758 have had 3 or more (~0.1 %).

# Logit of the churn rate, for values with sufficient counts (0 to 4, n >= 157)
free_plans_rates = df_train.groupby("n_free_plans")["is_churn"].mean().loc[:4]
fig, ax = plt.subplots()
np.log(free_plans_rates / (1 - free_plans_rates)).plot(marker="o", ax=ax);   # -2.44, -0.99, -0.64, -0.35, -0.32
plt.show()
# Observation: the churn rate increases with the number of free plans, but not linearly
#              on the logit scale. The jump is very marked between 0 and 1 free plan (8.0 % to 27.2 %,
#              +1.45 in logit), then the increases are much smaller (+0.35 from 1 to 2, +0.29 from 2 to 3,
#              +0.03 from 3 to 4). Beyond 4, the counts are small (n <= 68 per value) and the individual
#              rates unreliable; grouped together, however, these customers have a higher churn rate
#              (57.8 % for n_free_plans > 3, n = 472).
df_train.loc[df_train["n_free_plans"] > 3, "is_churn"].agg(["mean", "size"])

# Decision: variable transformed into 4 categories: 0, 1, 2, and 3 or more.
# Justification: a single linear coefficient would underestimate the jump between 0 and 1 free plan and
#                overestimate the effect of the following plans. Since the variable has only a few frequent
#                values, the categories lose almost no information. Values of 3 and more are grouped
#                because their counts are too small to estimate an effect per value (~0.1 % of
#                customers).
def free_plans_category(x):
    category = pd.Series(pd.NA, index=x.index, dtype="object")
    category[x == 0] = "0"
    category[x == 1] = "1"
    category[x == 2] = "2"
    category[x >= 3] = "3_or_more"
    return category

df_train["n_free_plans"] = free_plans_category(x = df_train["n_free_plans"])
df_valid["n_free_plans"] = free_plans_category(x = df_valid["n_free_plans"])

# Check: counts and churn rates of the 4 categories
df_train.groupby("n_free_plans")["is_churn"].agg(["mean", "size"])
# 0: 8.0 % (n = 742461); 1: 27.2 % (n = 29202); 2: 34.6 % (n = 2327); 3_or_more: 51.6 % (n = 758)


# ---------- n_past_churns (count → 6 categories) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["n_past_churns"], bins=len(df_train["n_past_churns"].unique()))
plt.show()

df_train.groupby("n_past_churns").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: the vast majority of customers have no past churn (n = 568176), many
#              have 1 (n = 176374), some have 2 (n = 18593) and very few have more.

# Logit of the churn rate, for values with sufficient counts (0 to 6, n >= 82)
past_churns_rates = df_train.groupby("n_past_churns")["is_churn"].mean().loc[:6]
fig, ax = plt.subplots()
np.log(past_churns_rates / (1 - past_churns_rates)).plot(marker="o", ax=ax);
plt.show()
# Observation: the relationship is not linear on the logit scale. Customers with 0 or 1 past churn
#              have a similar churn rate (8.7 % and 7.9 %). The rate doubles from 2 onwards (18.1 %)
#              and stays high at 3 (20.9 %), drops at 4 (14.7 %, n = 4184, so a real difference), then
#              rises again beyond 4, with small counts (n <= 507).
# Interpretation: a customer with 1 past churn has, by definition, come back after leaving; the
#                 risk only increases markedly with repeated back-and-forths.

# Decision: variable transformed into 6 categories: 0, 1, 2, 3, 4, and 5 or more.
# Justification: the shape is irregular (including the dip at 4), but each value from 0 to 4 has enough
#                customers to estimate its own effect. Values of 5 and more, which are rare, are grouped.
def past_churns_category(x):
    category = pd.Series(pd.NA, index=x.index, dtype="object")
    category[x == 0] = "0"
    category[x == 1] = "1"
    category[x == 2] = "2"
    category[x == 3] = "3"
    category[x == 4] = "4"
    category[x >= 5] = "5_or_more"
    return category

df_train["n_past_churns"] = past_churns_category(x=df_train["n_past_churns"])
df_valid["n_past_churns"] = past_churns_category(x=df_valid["n_past_churns"])

# Check: counts and churn rates of the 6 categories
df_train.groupby("n_past_churns")["is_churn"].agg(["mean", "size"])
# 5_or_more: 28.8 % (n = 605)


# ---------- recency_days (continuous → capped, spline) ----------

# Distribution (all values, then only from 0 to 100 days)
fig, ax = plt.subplots()
ax.hist(df_train["recency_days"], bins=100)
plt.show()

fig, ax = plt.subplots()
ax.hist(df_train["recency_days"].loc[df_train["recency_days"] <= 100], bins=100)
plt.show()

# Churn rate and counts for the first 30 values
df_train.groupby("recency_days").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
).head(30)

# Mean, minimum and maximum count per value: from 1 to 27 days, then beyond 27 days
df_train.loc[df_train["recency_days"].between(1, 27)].groupby("recency_days").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)["churn_n"].agg(["mean", "min", "max"])   # mean 21848, min 10809, max 24425
df_train.loc[df_train["recency_days"] > 27].groupby("recency_days").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)["churn_n"].agg(["mean", "min", "max"])   # mean 57, min 1, max 3143

# Observation: most customers have a very recent transaction. Many have a recency of 0 days
#              (n = 153658), and the values from 1 to 27 days each have about 21800 customers on
#              average. Beyond 27 days, the counts drop (57 customers per value on average;
#              3143 at most, at 28 days). This distribution reflects the cycle of monthly plans: most
#              customers renew about every 30 days.

# Logit of the churn rate for each value
recency_days_rates = df_train.groupby("recency_days")["is_churn"].mean()
fig, ax = plt.subplots()
np.log(recency_days_rates / (1 - recency_days_rates)).plot(marker="o", ax=ax);
plt.show()
# (The "divide by zero" warning comes from values that have very few customers and a churn rate
#  of 0 % or 100 %, whose logit is infinite.)

# Observation: the relationship is not linear on the logit scale and takes the form of a threshold:
#   - from 0 to 26 days: stable logit, around -2.6 (about 6 to 7 % churn; 4.0 % at 0 days);
#   - from 27 to about 60 days: very rapid increase (13.6 % at 27 days, 24.4 % at 28 days, then up to
#     about 75 %);
#   - beyond 60 days: high level, but very scattered, since each value has few customers.
#     A bump appears around 360 to 410 days, which corresponds to the length of annual plans.
# Interpretation: for a customer with a monthly plan, a recency of more than 30 days means they did not
#                 renew on the expected date. Recency should therefore be read relative to the plan length.

# Decision: variable capped at 90 days, then modelled with a spline whose knots are placed at the
#           observed changes in shape (for example 15, 28, 35 and 60 days).
# Justification: the threshold shape is neither linear nor a regular curve that levels off (log1p). Beyond
#                90 days, the counts per value are too small to describe a reliable shape. The
#                knots are placed by hand, since knots placed at quantiles would all fall
#                between 0 and 27 days (where most customers are) and would miss the increase.
# Planned improvement: a recency variable relative to the plan length (for example
#                      recency_days - last_plan_days, positive when the renewal date has passed).

RECENCY_DAYS_CAP = 90
df_train["recency_days"] = df_train["recency_days"].clip(upper=RECENCY_DAYS_CAP)
df_valid["recency_days"] = df_valid["recency_days"].clip(upper=RECENCY_DAYS_CAP)


# ---------- last_plan_days (continuous → 3 categories) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["last_plan_days"], bins=100)
plt.show()

# Churn rate and counts
df_train.groupby("last_plan_days").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: the vast majority of customers have last_plan_days = 30 (n = 754825, ~97 %). A few
#              other values have enough customers for a reliable churn rate (n > 1000: 90, 120,
#              180, 195 and 410 days), but many values have very few.

# Logit of the churn rate for each value
last_plan_days_rates = df_train.groupby("last_plan_days")["is_churn"].mean()
fig, ax = plt.subplots()
np.log(last_plan_days_rates / (1 - last_plan_days_rates)).plot(marker="o", ax=ax);
plt.show()
# Observation: the relationship is not linear. The churn rate is low for 30-day plans
#              (6.9 %) and high for almost all other lengths, short as well as long (from 50 % to more
#              than 90 % for the reliable values). Values with a rate of 0 % or 100 % (very small
#              counts) have an infinite logit.

# Decision: variable transformed into 3 categories, with the same groups as median_plan_days (values
#           from 28 to 31 days most likely also correspond to 1 month):
#   - short   : less than 28 days;
#   - monthly : 28 to 31 days;
#   - long    : more than 31 days.
# Justification: the variable represents a type of plan rather than a continuous quantity, and the
#                relationship with churn mainly contrasts monthly plans with the others; the categories
#                lose almost no information.
df_train["last_plan_days"] = plan_days_category(x=df_train["last_plan_days"])
df_valid["last_plan_days"] = plan_days_category(x=df_valid["last_plan_days"])

# Check: counts and churn rates of the 3 categories
df_train.groupby("last_plan_days")["is_churn"].agg(["mean", "size"])
# short: 83.1 % (n = 788); monthly: 6.9 % (n = 754829); long: 82.7 % (n = 19126)


# ---------- last_auto_renew (binary) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["last_auto_renew"], bins=100)
plt.show()

# Churn rate and counts
df_train.groupby("last_auto_renew").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: without automatic renewal at the last transaction, the churn rate is 40.8 %
#              (n = 90270), versus 4.7 % with it (n = 684478).

# Decision: variable retained as is (binary).


# ---------- last_is_cancel (binary) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["last_is_cancel"], bins=100)
plt.show()

# Churn rate and counts
df_train.groupby("last_is_cancel").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: when the last transaction is a cancellation, the churn rate is 55.1 %
#              (n = 13665), versus 8.0 % otherwise (n = 761083).

# Decision: variable retained as is (binary).


# ---------- last_free_plan (binary) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["last_free_plan"], bins=100)
plt.show()

# Churn rate and counts
df_train.groupby("last_free_plan").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: when the last transaction is a free plan, the churn rate is 85.5 %, versus
#              8.8 % otherwise. The effect is very strong, but it concerns only a few customers (n = 979, versus
#              773769): it will weigh little on the predictions overall, even if its coefficient is large.

# Decision: variable retained as is (binary).


# ---------- last_unpaid_plan (binary) ----------

# Distribution
fig, ax = plt.subplots()
ax.hist(df_train["last_unpaid_plan"], bins=100)
plt.show()

# Churn rate and counts
df_train.groupby("last_unpaid_plan").agg(
    churn_rate = ("is_churn", "mean"),
    churn_n = ("is_churn", "size")
)
# Observation: when the last transaction is an unpaid paid plan, the churn rate is 35.8 %,
#              versus 8.8 % otherwise. As for last_free_plan, few customers are concerned (n = 1661,
#              versus 773087).

# Decision: variable retained as is (binary).



# |-------------------------------------------------------------------------------------------
# | Imputation of NA values
# |-------------------------------------------------------------------------------------------

df_train.isna().sum()
df_valid.isna().sum()
# The remaining missing values are the following:
#        cumulative_days  = 4 (df_train); 1 (df_valid)
#        median_plan_days = 2 (df_train); 0 (df_valid)
#        last_plan_days   = 5 (df_train); 1 (df_valid)

# In every case, there are very few missing values. Whatever the decision taken
# to handle them, the impact will be negligible.

# cumulative_days is a continuous variable, so its 4 (df_train) and 1 (df_valid) missing values are replaced by the median of df_train.
# median_plan_days is a 3-category variable with ~97.8% of observations in "monthly", so its 2 (df_train) missing values are assigned to "monthly"
# last_plan_days is a 3-category variable with ~97.4% of observations in "monthly", so its 5 (df_train) and 1 (df_valid) missing values are assigned to "monthly"

# Parameters
MEDIAN_CUMULATIVE_DAYS = df_train["cumulative_days"].median()

# Function
def impute_missing(x, value_cumulative_days):
    x = x.copy()

    # cumulative_days:
    x.loc[x["cumulative_days"].isna(), "cumulative_days"] = value_cumulative_days

    # median_plan_days:
    x.loc[x["median_plan_days"].isna(), "median_plan_days"] = "monthly"

    # last_plan_days:
    x.loc[x["last_plan_days"].isna(), "last_plan_days"] = "monthly"

    return x

df_train = impute_missing(
    x=df_train,
    value_cumulative_days=MEDIAN_CUMULATIVE_DAYS
)

df_valid = impute_missing(
    x=df_valid,
    value_cumulative_days=MEDIAN_CUMULATIVE_DAYS
)

# Check
df_train.isna().sum().sum()   # expected: 0
df_valid.isna().sum().sum()   # expected: 0


# |-------------------------------------------------------------------------------------------
# | Redundancy check between median_plan_days and last_plan_days
# |-------------------------------------------------------------------------------------------

# median_plan_days and last_plan_days have the same categories and are two very similar variables:
#       median_plan_days is the median plan a customer chooses;
#       last_plan_days is the last plan recorded for each customer.
# We therefore test whether the two variables carry the same information, in which case one would be enough, or
# whether the usual plan carries information about churn beyond the last plan.
median_last_plan_days_table = pd.crosstab(df_train["median_plan_days"], df_train["last_plan_days"])
association(median_last_plan_days_table.values, method="cramer")
# Observation: strong association (Cramér's V = 0.59). 98.9 % of customers have the same plan type for both
#              variables (mostly monthly/monthly); about 8650 customers (1.1 %) changed plan
#              type.

# To find out whether these plan changes are informative, we compare the churn rate of customers who have the
# same last plan but a different usual plan.
df_train.groupby(["median_plan_days", "last_plan_days"])["is_churn"].agg(["mean", "size"])
# Observation: for the same last plan, the usual plan clearly changes the churn rate. For example, among
#              customers whose last plan is monthly, those who are usually monthly leave at
#              6.8 %, versus 32.7 % for those coming from a long plan and 41.3 % for those coming
#              from a short plan. The change of plan type therefore carries information.

# Decision: last_plan_days is retained (current situation, that of the plan about to expire), and
#           median_plan_days is replaced by an indicator of a change of plan type (plan_changed),
#           which keeps the useful information without repeating that of last_plan_days.
df_train["plan_changed"] = (df_train["median_plan_days"] != df_train["last_plan_days"]).astype(int)
df_valid["plan_changed"] = (df_valid["median_plan_days"] != df_valid["last_plan_days"]).astype(int)

# Check: churn rate depending on whether the customer changed plan type or not
df_train.groupby("plan_changed")["is_churn"].agg(["mean", "size"])


# |-------------------------------------------------------------------------------------------
# | Redundancy check between prop_auto_renew and last_auto_renew
# |-------------------------------------------------------------------------------------------

# prop_auto_renew and last_auto_renew are two very similar variables:
#       prop_auto_renew is the proportion of automatic renewal for each customer;
#       last_auto_renew is the automatic renewal status of the last plan recorded for each customer.
# We therefore test whether the two variables carry the same information, in which case one would be enough, or
# whether the automatic renewal history carries information beyond the status at the last transaction.
prop_last_auto_renew_table = pd.crosstab(df_train["prop_auto_renew"], df_train["last_auto_renew"])
association(prop_last_auto_renew_table.values, method="cramer")
# Observation: very strong association (Cramér's V = 0.95).

df_train.groupby(["prop_auto_renew", "last_auto_renew"])["is_churn"].agg(["mean", "size"])
# Observation:
#       When last_auto_renew = 0 (automatic renewal for the last subscription period is OFF), the mean churn rate is almost identical whether the customer never turned on automatic renewal in the past (prop_auto_renew = never) or turned it on sometimes (prop_auto_renew = sometimes) (40.8 % and 40.4 %)
#       When last_auto_renew = 1 (automatic renewal for the last subscription period is ON), the mean churn rate differs between prop_auto_renew = always and prop_auto_renew = sometimes, so in this case the customer's history before their last subscription seems to affect the churn rate (4.2 % for always, 10.2 % for sometimes).

# Decision: the 3 categories below are created to make a single variable from these two variables, keeping only the categories present in these two variables
#       last_auto_renew = 0 (regardless of prop_auto_renew) -> auto_renew_status = off_now
#       last_auto_renew = 1 and prop_auto_renew = sometimes -> auto_renew_status = on_recently
#       last_auto_renew = 1 and prop_auto_renew = always    -> auto_renew_status = on_always
# Thus, last_auto_renew and prop_auto_renew are removed from the model and replaced by auto_renew_status.
def auto_renew_status(data):
    status = pd.Series(pd.NA, index=data.index, dtype="object")
    status[data["last_auto_renew"] == 0]                                              = "off_now"
    status[(data["last_auto_renew"] == 1) & (data["prop_auto_renew"] == "sometimes")] = "on_recently"
    status[(data["last_auto_renew"] == 1) & (data["prop_auto_renew"] == "always")]    = "on_always"
    return status

df_train["auto_renew_status"] = auto_renew_status(df_train)
df_valid["auto_renew_status"] = auto_renew_status(df_valid)

# Check
df_train.groupby("auto_renew_status")["is_churn"].agg(["mean", "size"])
df_train["auto_renew_status"].isna().sum()   # expected: 0


# |-------------------------------------------------------------------------------------------
# | Variable treatments for the model (summary of the decisions above)
# |-------------------------------------------------------------------------------------------
# Each variable retained for the model is listed once, according to the treatment decided during
# the exploration. These lists are used to build the model.

LINEAR_VARS      = ["n_cancels"]                                     # continuous, linear on the logit scale: used as is
LOG_VARS         = []                                                # continuous, regular curve that levels off: log1p
SPLINE_VARS      = ["cumulative_days", "recency_days"]               # continuous, irregular relation: spline
CATEGORICAL_VARS = ["city", "registered_via", "auto_renew_status",
                    "n_free_plans", "n_past_churns", "last_plan_days"]   # few distinct values, or categorical
BINARY_VARS      = ["gender_missing", "last_is_cancel", "last_free_plan",
                    "last_unpaid_plan", "plan_changed"]                  # 0/1 indicators: used as is

# |-------------------------------------------------------------------------------------------
# | Multicollinearity: generalized VIF (GVIF) of the retained variables
# |-------------------------------------------------------------------------------------------

compute_gvif(df_train, LINEAR_VARS, SPLINE_VARS, BINARY_VARS, CATEGORICAL_VARS)


#-------------------------------------------------------------------------------------------
# Perfect collinearity: city and registered_via
#-------------------------------------------------------------------------------------------

# Check: are the customers with city == "missing" exactly those
# with registered_via == "missing"? And do they all have gender_missing == 1?
print(pd.crosstab(df_train["city"] == "missing",
                  df_train["registered_via"] == "missing"))
print(pd.crosstab(df_train["city"] == "missing",
                  df_train["gender_missing"]))

# Most frequent categories, learned on the training set only
CITY_MODE = df_train.loc[df_train["city"] != "missing", "city"].mode()[0]
VIA_MODE = df_train.loc[df_train["registered_via"] != "missing", "registered_via"].mode()[0]
print(CITY_MODE, VIA_MODE)


def add_profile_status(df):
    """Creates profile_status and removes the "missing" category from city and registered_via."""
    df = df.copy()
    no_profile = df["city"] == "missing"
    # np.select keeps the first true condition
    df["profile_status"] = np.select(
        [no_profile, df["gender_missing"] == 1],
        ["no_profile", "no_gender"],
        default="complete",
    )
    df["city"] = df["city"].replace("missing", CITY_MODE)
    df["registered_via"] = df["registered_via"].replace("missing", VIA_MODE)
    return df

df_train = add_profile_status(df_train)
df_valid = add_profile_status(df_valid)

# Churn rate per profile status
print(df_train.groupby("profile_status")["is_churn"].agg(["mean", "size"]))

# Updated lists: gender_missing replaced by profile_status
CATEGORICAL_VARS = ["city", "registered_via", "profile_status", "auto_renew_status",
                    "n_free_plans", "n_past_churns", "last_plan_days"]
BINARY_VARS = ["last_is_cancel", "last_free_plan", "last_unpaid_plan", "plan_changed"]


# |-------------------------------------------------------------------------------------------
# | Multicollinearity: generalized VIF (GVIF) of the retained variables
# |-------------------------------------------------------------------------------------------

compute_gvif(df_train, LINEAR_VARS, SPLINE_VARS, BINARY_VARS, CATEGORICAL_VARS)

# Observation: after the correction, all variables have a GVIF_adj < 2.2 (equivalent to a VIF < 5).
#              The highest values are last_free_plan (1.93) and last_plan_days (1.73), two
#              related variables (a free plan often has a length other than 30 days).
# Decision: no variable removed.


# |-------------------------------------------------------------------------------------------
# | Export of the datasets prepared for modelling
# |-------------------------------------------------------------------------------------------
MODEL_COLS = ["msno", "is_churn"] + LINEAR_VARS + SPLINE_VARS + CATEGORICAL_VARS + BINARY_VARS
df_train[MODEL_COLS].to_parquet(data_dir / "model_train.parquet", index=False)
df_valid[MODEL_COLS].to_parquet(data_dir / "model_valid.parquet", index=False)

# Export of the variable lists, so that the modelling script uses exactly the same ones
model_vars = {
    "linear":      LINEAR_VARS,
    "log":         LOG_VARS,
    "spline":      SPLINE_VARS,
    "categorical": CATEGORICAL_VARS,
    "binary":      BINARY_VARS,
}
with open(data_dir / "model_vars.json", "w") as f:
    json.dump(model_vars, f, indent=4)
