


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
from pathlib import Path
import duckdb


# |-------------------------------------------------------------------------------------------
# | Create function with each view
# |-------------------------------------------------------------------------------------------
def create_clean_views(con):
    """Create the cleaned views (train_clean, members_clean, transactions_clean, user_logs_clean).
    
        Arguments:
        con: DuckDB connection in which the views are created (e.g., con = duckdb.connect())
    """

    # train view
    con.sql(f"""
    CREATE OR REPLACE VIEW train_clean AS
    SELECT
        msno,
        is_churn
    FROM '{data_dir / "train_v2.parquet"}'
    """)

    # members view
    con.sql(f"""
    CREATE OR REPLACE VIEW members_clean AS
    SELECT
        msno,
        city,
        CASE WHEN bd BETWEEN 15 AND 80 THEN bd ELSE NULL END AS bd,       -- outliers turned to NULL (see 02_explore_data.py)
        gender,
        registered_via,
        strptime(CAST(registration_init_time AS VARCHAR), '%Y%m%d')::DATE AS registration_init_time
    FROM '{data_dir / "members_v3.parquet"}'
    """)

    # transactions view
    con.sql(f"""
    CREATE OR REPLACE VIEW transactions_clean AS
    SELECT
        msno,
        payment_method_id,
        CASE WHEN payment_plan_days = 0 THEN NULL ELSE payment_plan_days END AS payment_plan_days,
        CASE 
            WHEN payment_plan_days = 0 THEN NULL                            -- not recorded (2015)
            WHEN plan_list_price = 0 AND actual_amount_paid != 0 THEN NULL  -- unexplained (n = 3)
            ELSE plan_list_price
        END AS plan_list_price,
        actual_amount_paid,
        is_auto_renew,
        strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d')::DATE AS transaction_date,
        CASE
            WHEN membership_expire_date < (SELECT MIN(transaction_date) FROM '{data_dir / "transactions_all.parquet"}') THEN NULL   -- before first transaction date: impossible
            ELSE strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d')::DATE
        END AS membership_expire_date,
        is_cancel,
        source
    FROM '{data_dir / "transactions_all.parquet"}'
    """)

    # user_logs view
    con.sql(f"""
    CREATE OR REPLACE VIEW user_logs_clean AS
    WITH flagged AS (
        SELECT
            *,
            60 * (0.25 * num_50 + 0.50 * num_75 + 0.75 * num_985 + 0.985 * num_100) > 60*60*24 AS impossible_counts
        FROM '{data_dir / "user_logs_all.parquet"}'
    )
    SELECT
        msno,
        strptime(CAST(date AS VARCHAR), '%Y%m%d')::DATE AS date,
        CASE WHEN impossible_counts THEN NULL ELSE num_25  END AS num_25,     -- impossible counts for one day
        CASE WHEN impossible_counts THEN NULL ELSE num_50  END AS num_50,
        CASE WHEN impossible_counts THEN NULL ELSE num_75  END AS num_75,
        CASE WHEN impossible_counts THEN NULL ELSE num_985 END AS num_985,
        CASE WHEN impossible_counts THEN NULL ELSE num_100 END AS num_100,
        CASE WHEN impossible_counts THEN NULL ELSE num_unq END AS num_unq,
        CASE
            WHEN impossible_counts THEN NULL
            WHEN total_secs < 0 OR total_secs > (60*60*24) THEN NULL          -- impossible for one day
            ELSE total_secs
        END AS total_secs,
        source
    FROM flagged
    """)
