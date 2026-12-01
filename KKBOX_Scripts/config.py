
# |-------------------------------------------------------------------------------------------
# | Project paths (defined once, imported by the other scripts)
# |-------------------------------------------------------------------------------------------
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]   # folder containing KKBOX_Data/ and KKBOX_Scripts/
DATA_DIR = PROJECT_DIR / "KKBOX_Data"               # Kaggle files and Parquet files (ignored by Git)

# Cutoff date for features: only data up to this date is used to build features for train_v2
# (memberships expiring in March 2017). See README.
CUTOFF_DATE_TRAIN = "2017-02-28"

