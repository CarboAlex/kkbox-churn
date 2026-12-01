

# This script converts the raw data (downloaded from Kaggle) to .parquet to save disk space. See the link below to download the data. 
# https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data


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
# | Create function to convert csv to parquet
# |-------------------------------------------------------------------------------------------
def csv_to_parquet(dir, csv_names, parquet_name, delete_csv=True):
    """
    Convert one or several CSV files into a single parquet file.

    Arguments description:
        dir = input .csv and output .parquet files directory
        csv_names = list of file name (example: ["test_data.csv"]) or files name (example: ["test_data.csv", "test_data_v2.csv"]) in version order (i.e., v1, v2, v3...; if applicable)
        parquet_name = output .parquet file name (example: "test_data.parquet")
        delete_csv = True (default; will delete file or files specified in csv_names) or False (won't delete)
    """
    # Create input csv and output parquet path objects
    output_path = dir / parquet_name
    output_path_tmp = output_path.with_name(f"{output_path.name}.tmp")
    csv_paths = [dir / name for name in csv_names]

    if output_path.exists():
        print(f"The file '{parquet_name}' already exists. No action required.")
        return

    # Security check: Make sure that all original CSV files exist
    exists_list = []
    for i in csv_paths:
        exists_list.append(Path(i).exists())
    if not all(exists_list):
        print("Error: One or more source CSV files cannot be found.")
        return 

    # Security check done, all csv exist, so the query for conversion to .parquet is created    
    if all(exists_list):
        print("Creating the parquet file...")

        # Create query: if there is only one csv file (using .tmp file, so that if the conversion stops while still in process, it doesn't create an incomplete file without us knowing)
        if len(csv_paths) == 1:
            query = f"COPY (SELECT * FROM '{csv_paths[0]}') TO '{output_path_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        
        # Create query: if there are more than one csv file
        else:
            # Create an individual query for each dataset to combine
            queries = []
            for i in range(len(csv_paths)):
                queries.append(f"SELECT *, 'V{i+1}' AS source FROM '{csv_paths[i]}'")
                    
            # Create the combining and exporting query
            query = " UNION ALL ".join(queries)
            query = f"COPY ({query}) TO '{output_path_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)"

    # Launch conversion
    duckdb.sql(query)

    # Now that the .parquet.tmp file is fully created, rename it (removing .tmp)
    output_path_tmp.rename(output_path)

    # Verify that the file has been created and is not empty before deleting the CSV files
    if delete_csv and output_path.exists() and output_path.stat().st_size > 0:
        print("Conversion successful; original CSV files are deleted.")
        for i in csv_paths:
            i.unlink()


# |-------------------------------------------------------------------------------------------
# | train dataset
# |-------------------------------------------------------------------------------------------
csv_to_parquet(
    dir = data_dir,
    csv_names = ["train_v2.csv"], 
    parquet_name = "train_v2.parquet", 
    delete_csv = True
    )

# |-------------------------------------------------------------------------------------------
# | members dataset
# |-------------------------------------------------------------------------------------------
csv_to_parquet(
    dir = data_dir,
    csv_names = ["members_v3.csv"], 
    parquet_name = "members_v3.parquet", 
    delete_csv = True
    )

# |-------------------------------------------------------------------------------------------
# | transactions dataset (transactions.csv + transactions_v2.csv combined)
# |-------------------------------------------------------------------------------------------
csv_to_parquet(
    dir = data_dir,
    csv_names = ["transactions.csv", "transactions_v2.csv"], 
    parquet_name = "transactions_all.parquet", 
    delete_csv = True
    )


# |-------------------------------------------------------------------------------------------
# | user_logs (user_logs.csv + user_logs_v2.csv combined)
# |-------------------------------------------------------------------------------------------
csv_to_parquet(
    dir = data_dir,
    csv_names = ["user_logs.csv", "user_logs_v2.csv"], 
    parquet_name = "user_logs_all.parquet", 
    delete_csv = True
    )
