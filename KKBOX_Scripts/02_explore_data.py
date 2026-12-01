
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
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import duckdb


# |-------------------------------------------------------------------------------------------
# | train dataset
# |-------------------------------------------------------------------------------------------

# ---------- Columns description ----------
# msno = ID
# is_churn = 0 for not churned, 1 for churned

data_dir_train = data_dir / "train_v2.parquet"

# ---------- Explore train data ----------
duckdb.sql(f"SELECT * FROM '{data_dir_train}' LIMIT 6")

duckdb.sql(f"SELECT COUNT(*) FROM '{data_dir_train}'") # 970960 lines (or clients)
duckdb.sql(f"SELECT COUNT(*) - COUNT(COLUMNS(*)) FROM '{data_dir_train}'") # No missing values
duckdb.sql(f"""
    SELECT msno, COUNT(*) AS n_total
    FROM '{data_dir_train}'
    GROUP BY msno
    HAVING COUNT(*) > 1
    """) # No duplicated msno

duckdb.sql(f"""
    SELECT 
        is_churn,
        COUNT(*) AS n,
        100 * COUNT(*) / SUM(COUNT(*)) OVER() AS pct
    FROM '{data_dir_train}'
    GROUP BY is_churn
    """) # ~9% churn

# The view is created in clean_views.py


# |-------------------------------------------------------------------------------------------
# | members dataset
# |-------------------------------------------------------------------------------------------

# ---------- Columns description ----------
# msno = ID
# city = city
# bd: age
# gender = female, male NaN
# registered_via: registration method
# registration_init_time: format %Y%m%d

data_dir_members = data_dir / "members_v3.parquet"

# ---------- Explore members data ----------
duckdb.sql(f"SELECT * FROM '{data_dir_members}' LIMIT 6")

duckdb.sql(f"SELECT COUNT(*) FROM '{data_dir_members}'") # 6769473 clients
duckdb.sql(f"""
    SELECT COUNT(*) - COUNT(COLUMNS(*))
    FROM '{data_dir_members}'
    """) # 4429505 missing values (NULL) in gender. No missing values in any other column
4429505 / 6769473 # ~65% missing values


# msno
duckdb.sql(f"""
    SELECT msno, COUNT(*) AS n_total
    FROM '{data_dir_members}'
    GROUP BY msno
    HAVING COUNT(*) > 1
    """) # No duplicated client
    
# city
duckdb.sql(f"""
    SELECT city, COUNT(*) AS n_total
    FROM '{data_dir_members}'
    GROUP BY city
    """).df() # Does not seem to have any outlier

# bd
# Observation: bd contains outliers and implausible values. The Kaggle page only states that "this
#              column has outlier values ranging from -7000 to 2015, please use your judgement".
# Decision:    values below 15 or above 80 are set to NULL in members_clean.
# Rationale:   15 is the legal working age in Taiwan (minimum age to plausibly pay for a subscription),
#              and 80 approximates life expectancy in Taiwan. These conservative bounds remove
#              implausible ages while keeping the realistic range.
duckdb.sql(f"""
    SELECT bd, COUNT(*) AS n_total
    FROM '{data_dir_members}'
    GROUP BY bd
    ORDER BY bd DESC
    """).df()

# gender
duckdb.sql(f"""
    SELECT gender, COUNT(*) AS n_total
    FROM '{data_dir_members}'
    GROUP BY gender
    """).df() # Missing values (NULL), as noted above, but no unexpected values (e.g., different spellings of male or female)

# registered_via
# Observation: some values stand out, such as -1 (negative) or 1, 10 and 18 (much less frequent than
#              the others). The Kaggle page provides no information about these codes.
# Decision:    all values are kept as is.
# Rationale:   registered_via is a categorical code; rare or unusual codes are not necessarily errors,
#              and nothing indicates they are invalid.
duckdb.sql(f"""
    SELECT registered_via, COUNT(*) AS n_total
    FROM '{data_dir_members}'
    GROUP BY registered_via
    ORDER BY registered_via ASC
    """).df()

# registration_init_time
duckdb.sql(f"""
    SELECT registration_init_time, COUNT(*) AS n_total
    FROM '{data_dir_members}'
    GROUP BY registration_init_time
    ORDER BY n_total DESC
    """).df()

duckdb.sql(f"""
    SELECT 
        MIN(registration_init_time) AS min,
        MAX(registration_init_time) AS max
    FROM '{data_dir_members}'
    """).df() # Ranges between 2004-03-26 and 2017-04-29, so no outliers

# The view is created in clean_views.py
# Variables used for modeling are created later in 03_build_features.py


# |-------------------------------------------------------------------------------------------
# | transactions dataset (transactions.csv + transactions_v2.csv combined)
# |-------------------------------------------------------------------------------------------

# ---------- Columns description ----------
# msno: user id
# payment_method_id: payment method
# payment_plan_days: length of membership plan in days
# plan_list_price: in New Taiwan Dollar (NTD)
# actual_amount_paid: in New Taiwan Dollar (NTD)
# is_auto_renew
# transaction_date: format %Y%m%d
# membership_expire_date: format %Y%m%d
# is_cancel: whether or not the user canceled the membership in this transaction.

data_dir_transactions = data_dir / "transactions_all.parquet"

# ---------- Explore transactions data ----------
duckdb.sql(f"SELECT * FROM '{data_dir_transactions}' LIMIT 6")

duckdb.sql(f"SELECT COUNT(*) FROM '{data_dir_transactions}'") # 22978755 transactions (there are many clients with more than one transaction)
duckdb.sql(f"""
    SELECT COUNT(*) - COUNT(COLUMNS(*))
    FROM '{data_dir_transactions}'
    """) # No NaN in any column

# payment_method_id
duckdb.sql(f"""
    SELECT payment_method_id, COUNT(*) AS n_total
    FROM '{data_dir_transactions}'
    GROUP BY payment_method_id
    """).df() # Some payment methods are less common than others, but there's no need to worry. 

# payment_plan_days
# Observation: 872,342 transactions (3.8%) have payment_plan_days = 0. Almost all of them date from
#              2015 (4 rows in 2016-2017), all have plan_list_price = 0, and they span most payment
#              methods. The amounts actually paid match regular prices (149 = 1 month,
#              894 = 6 x 149, 1788 = 12 x 149), so customers did pay for a regular subscription.
# Decision:    payment_plan_days = 0 and plan_list_price = 0 are treated as missing values (set to NULL
#              in transactions_clean). Rows are kept, since the transaction itself is valid.
# Rationale:   these zeros most likely reflect plan length and list price not being recorded in 2015,
#              not real 0-day plans. Since they are restricted to 2015, they will not affect features
#              computed on recent transactions.

# Distribution of plan lengths
duckdb.sql(f"""
    SELECT
        payment_plan_days,
        COUNT(*)                                         AS n,
        ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
    FROM '{data_dir_transactions}'
    GROUP BY payment_plan_days
    ORDER BY payment_plan_days
""").df()

# Share of payment_plan_days = 0, by year of transaction
duckdb.sql(f"""
    SELECT
        LEFT(CAST(transaction_date AS VARCHAR), 4)                       AS transaction_year,
        COUNT(*)                                                         AS n_transactions,
        COUNT(*) FILTER (WHERE payment_plan_days = 0)                    AS n_zero_days,
        ROUND(100 * COUNT(*) FILTER (WHERE payment_plan_days = 0) / COUNT(*), 2) AS pct_zero_days
    FROM '{data_dir_transactions}'
    GROUP BY transaction_year
    ORDER BY transaction_year
""").df()

# Profile of these transactions: is plan_list_price always 0? What was actually paid?
duckdb.sql(f"""
    SELECT
        COUNT(*)                                        AS n_zero_days,
        COUNT(*) FILTER (WHERE plan_list_price != 0)    AS n_list_price_not_zero,
        COUNT(*) FILTER (WHERE actual_amount_paid = 0)  AS n_paid_zero
    FROM '{data_dir_transactions}'
    WHERE payment_plan_days = 0
""").df()

duckdb.sql(f"""
    SELECT actual_amount_paid, COUNT(*) AS n
    FROM '{data_dir_transactions}'
    WHERE payment_plan_days = 0
    GROUP BY actual_amount_paid
    ORDER BY n DESC
    LIMIT 10
""").df()


# plan_list_price
# Observation: apart from 0, no outliers in plan_list_price. 1,516,957 transactions have
#              plan_list_price = 0: 872,342 of them also have payment_plan_days = 0 (2015 records,
#              see payment_plan_days). The remaining 644,615 have a real plan length (mostly 7 days,
#              also 1, 10 or 14 days, and a few longer plans), span 2015 to 2017, and all but 3 have
#              actual_amount_paid = 0.
# Decision:    plan_list_price = 0 is kept as is when actual_amount_paid = 0. The 3 transactions with
#              plan_list_price = 0 but actual_amount_paid > 0 are set to NULL in transactions_clean
#              (in addition to the payment_plan_days = 0 case, see payment_plan_days).
# Rationale:   a plan with a list price of 0 and nothing paid is consistent, and most likely
#              corresponds to free plans (free trials or promotions). This is more plausible for plans
#              of 30 days or less, but free longer plans may also exist, so all of these zeros are kept.
#              A payment on a plan listed at 0 cannot be explained with the available information.

# Distribution of list prices
duckdb.sql(f"""
    SELECT plan_list_price, COUNT(*) AS n_total
    FROM '{data_dir_transactions}'
    GROUP BY plan_list_price
""").df()

# Profile of plan_list_price = 0 (payment_plan_days = 0 excluded: already explained above)
duckdb.sql(f"""
    SELECT
        COUNT(*)                                   AS n,
        payment_plan_days,
        plan_list_price,
        actual_amount_paid,
        LEFT(CAST(transaction_date AS VARCHAR), 4) AS transaction_year
    FROM '{data_dir_transactions}'
    WHERE plan_list_price = 0 AND payment_plan_days != 0
    GROUP BY ALL
    ORDER BY payment_plan_days, transaction_year
""").df()


# actual_amount_paid
# Observation: some amounts are unusual (e.g., 1), but no further information is available to
#              explain them. 1,218,324 transactions have actual_amount_paid = 0. Apart from the
#              payment_plan_days = 0 case (see payment_plan_days), they fall into two groups:
#              - plan_list_price = 0 (n=644612): free plans, mostly 7 days (see plan_list_price);
#              - plan_list_price > 0 (n=560851): regular plans not paid, mostly 30-day plans
#                listed at 149, in 2015-2017.
# Decision:    all values are kept as is.
# Rationale:   the first group corresponds to free plans. The second group most likely reflects
#              100% promotions (e.g., first month free) or failed automatic payments. Both cases are
#              plausible, and both are informative for churn prediction: the difference between
#              plan_list_price and actual_amount_paid will be used as a discount feature.

# Distribution of amounts paid
duckdb.sql(f"""
    SELECT actual_amount_paid, COUNT(*) AS n_total
    FROM '{data_dir_transactions}'
    GROUP BY actual_amount_paid
    ORDER BY actual_amount_paid
""").show(max_rows=100000)

# actual_amount_paid = 0: free plans vs regular plans not paid (payment_plan_days = 0 excluded)
duckdb.sql(f"""
    SELECT
        plan_list_price = 0 AS free_plan,
        COUNT(*)            AS n
    FROM '{data_dir_transactions}'
    WHERE actual_amount_paid = 0 AND payment_plan_days != 0
    GROUP BY free_plan
""").df()

# Profile of actual_amount_paid = 0 (payment_plan_days = 0 excluded: already explained above)
duckdb.sql(f"""
    SELECT
        COUNT(*)                                   AS n,
        payment_plan_days,
        plan_list_price,
        actual_amount_paid,
        LEFT(CAST(transaction_date AS VARCHAR), 4) AS transaction_year
    FROM '{data_dir_transactions}'
    WHERE actual_amount_paid = 0 AND payment_plan_days != 0
    GROUP BY ALL
    ORDER BY payment_plan_days, plan_list_price, transaction_year
""").df()

# is_auto_renew
duckdb.sql(f"""
    SELECT
        is_auto_renew,
        COUNT(*) AS n
    FROM '{data_dir_transactions}'
    GROUP BY is_auto_renew
    """).df() # Only 0 and 1 (about 85% of transactions with auto-renewal), no missing values

# transaction_date
duckdb.sql(f"""
    SELECT COUNT(*) FILTER (WHERE try_strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d') IS NULL) AS n_invalid_dates
    FROM '{data_dir_transactions}'
    """) # All values are valid dates

duckdb.sql(f"""
    SELECT
        MIN(transaction_date) AS min,
        MAX(transaction_date) AS max
    FROM '{data_dir_transactions}'
    """) # Ranges between 2015-01-01 and 2017-03-31, so no outliers



# membership_expire_date
# Observation: membership_expire_date ranges from 1970-01-01 to 2036-10-15. 9,840 transactions have an
#              expiration date before 2015-01-01 (first transaction date of the dataset), including 
#              1970-01-01, a common placeholder for missing dates.
# Decision:    expiration dates before 2015-01-01 are set to NULL in transactions_clean. All other dates
#              are kept as is.
# Rationale:   a membership cannot expire before the first recorded transaction. Other unusual dates can
#              be explained by the cumulative nature of the expiration date.
duckdb.sql(f"""
    SELECT COUNT(*) FILTER (WHERE try_strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d') IS NULL) AS n_invalid_dates
    FROM '{data_dir_transactions}'
    """) # All values are valid dates

duckdb.sql(f"""
    SELECT
        MIN(membership_expire_date) AS min,
        MAX(membership_expire_date) AS max
    FROM '{data_dir_transactions}'
    """) # Ranges between 1970-01-01 and 2036-10-15, so there could be outliers

# Rows where the membership expires before the first transaction date of the dataset
duckdb.sql(f"""
    SELECT *
    FROM '{data_dir_transactions}'
    WHERE membership_expire_date < (SELECT MIN(transaction_date) FROM '{data_dir_transactions}')
    """).df() # 9840 transactions for which membership expiration date can't be explained and is likely an error. They are converted to NULL

# is_cancel
duckdb.sql(f"""
    SELECT 
        is_cancel,
        COUNT(*) AS n
    FROM '{data_dir_transactions}'
    GROUP BY is_cancel
    """) # No NA, no outliers


# The view is created in clean_views.py
# Variables used for modeling are created later in 03_build_features.py


# |-------------------------------------------------------------------------------------------
# | user_logs dataset (user_logs.csv + user_logs_v2.csv combined)
# |-------------------------------------------------------------------------------------------

# ---------- Columns description ----------
# Daily user logs describing listening behaviors of a user (one row per client per day)
# msno: user id
# date: format %Y%m%d
# num_25: # of songs played less than 25% of the song length
# num_50: # of songs played between 25% to 50% of the song length
# num_75: # of songs played between 50% to 75% of of the song length
# num_985: # of songs played between 75% to 98.5% of the song length
# num_100: # of songs played over 98.5% of the song length
# num_unq: # of unique songs played
# total_secs: total seconds played

data_dir_user_logs = data_dir / "user_logs_all.parquet"

# ---------- Explore user_logs data ----------
duckdb.sql(f"SELECT * FROM '{data_dir_user_logs}' LIMIT 6").df()

# Number of rows and clients, and duplicated (msno, date) pairs (only one row per client per day is expected)
duckdb.sql(f"""
    SELECT
        COUNT(*)                                       AS n_rows,
        COUNT(DISTINCT msno)                           AS n_clients,
        COUNT(*) - COUNT(DISTINCT (msno, date))        AS n_duplicated_msno_date
    FROM '{data_dir_user_logs}'
""").df()

duckdb.sql(f"""
    SELECT COUNT(*) - COUNT(COLUMNS(*))
    FROM '{data_dir_user_logs}'
""").df() # No missing values

# Duplicates between V1 and V2 (could have been introduced when the two files were combined)
duckdb.sql(f"""
    SELECT COUNT(*) AS n_duplicates_v1_v2
    FROM (
        SELECT * EXCLUDE (source) FROM '{data_dir_user_logs}' WHERE source = 'V1'
        INTERSECT
        SELECT * EXCLUDE (source) FROM '{data_dir_user_logs}' WHERE source = 'V2'
    )
""").df() # No duplicates between V1 and V2

# date
duckdb.sql(f"""
    SELECT COUNT(*) FILTER (WHERE try_strptime(CAST(date AS VARCHAR), '%Y%m%d') IS NULL) AS n_invalid_dates
    FROM '{data_dir_user_logs}'
    """) # All values are valid dates

duckdb.sql(f"""
    SELECT *
    FROM '{data_dir_user_logs}'
    WHERE date < (SELECT MIN(transaction_date) FROM '{data_dir_transactions}')
    """) # No dates before the first transaction date

duckdb.sql(f"""
    SELECT
        MIN(date) AS min,
        MAX(date) AS max
    FROM '{data_dir_user_logs}'
    """) # Ranges from 2015-01-01 to 2017-03-31, which matches the period documented on the Kaggle page

# num_25, num_50, num_75, num_985, num_100, num_unq, total_secs
# Observation: minimum values are plausible (no negative counts, num_unq >= 1), but some maximum values
#              are impossible for one day (e.g., num_100 = 42,004 songs fully played).
#              - 5,802 rows imply more than 24 hours of listening based on their song counts alone
#                (see minimum listening time below);
#              - total_secs has 61,493 negative values (down to -9.223372e+15) and 147,193 values
#                above 86,400 (number of seconds in a day), up to 9.223372e+15. Values just above
#                86,400 decrease continuously, with no natural cut-off.
# Decision:    in user_logs_clean, all listening columns (num_*, num_unq, total_secs) are set to NULL
#              for the 5,802 rows with impossible song counts, and total_secs is set to NULL when it is
#              below 0 or above 86,400. Rows are kept.
# Rationale:   each row covers one day, so listening time cannot be negative or exceed 86,400 seconds.
#              For song counts, each play lasts at least a fraction of the song (25% for num_50, 50% for
#              num_75, 75% for num_985, 98.5% for num_100; num_25 has no lower bound). Assuming songs
#              last at least 60 seconds (a conservative assumption), the minimum listening time implied
#              by the counts cannot exceed one day. When counts are impossible, the whole row is
#              unreliable. These rows represent a very small share of the data.

# Minimum and maximum of each listening column
duckdb.sql(f"""
    SELECT
        MIN(COLUMNS(* EXCLUDE (msno, date, source))),
        MAX(COLUMNS(* EXCLUDE (msno, date, source)))
    FROM '{data_dir_user_logs}'
""").df()

# Rows whose song counts imply more than one day of listening (songs of at least 60 s; num_25 has no lower bound)
duckdb.sql(f"""
    SELECT COUNT(*) AS n_impossible_rows
    FROM '{data_dir_user_logs}'
    WHERE 60 * (0.25 * num_50 + 0.50 * num_75 + 0.75 * num_985 + 0.985 * num_100) > 60*60*24
""").df()


# Negative listening times (total_secs)
duckdb.sql(f"""
    SELECT *
    FROM '{data_dir_user_logs}'
    WHERE total_secs < 0
""").df()

# Listening times longer than one day (total_secs)
duckdb.sql(f"""
    SELECT COUNT(*)
    FROM '{data_dir_user_logs}'
    WHERE total_secs > (60*60*24)
""").df()


# The view is created in clean_views.py
# Variables used for modeling are created later in 03_build_features.py

