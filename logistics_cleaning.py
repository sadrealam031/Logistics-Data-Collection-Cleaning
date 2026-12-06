
import pandas as pd
import numpy as np
import os

# Step 1: Dataset file path
file_path = "dataset/yellow_tripdata_2025-01.parquet"

# Step 2: Check whether file exists
if os.path.exists(file_path):

    # Step 3: Load dataset
    df = pd.read_parquet(file_path)

    original_rows = len(df)
    original_columns = len(df.columns)
    original_missing = df.isnull().sum().sum()

    print("Dataset loaded successfully!")

    # Step 4: Display first five records
    print("\nFirst Five Records:")
    print(df.head())

    # Step 5: Dataset dimensions
    print("\nDataset Shape:")
    print(df.shape)

    # Step 6: Column names
    print("\nColumn Names:")
    print(df.columns.tolist())

    # Step 7: Dataset information
    print("\nDataset Information:")
    df.info()

else:
    print("Dataset file not found!")

# Step 8: Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

# Step 9: Total missing values

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())


# ***==========================================***
# STEP 4: DATA QUALITY ANALYSIS
# ****==========================================***

print("\n========== DATA QUALITY ANALYSIS ==========")

# 1. Check missing value patterns
missing_columns = df.columns[df.isnull().any()].tolist()

print("\nColumns with Missing Values:")
print(missing_columns)

# Check whether missing values occur in the same rows
missing_pattern = df[missing_columns].isnull().all(axis=1).sum()

print("\nRows where all six fields are missing:")
print(missing_pattern)

# 2. Check duplicate records
duplicate_count = df.duplicated().sum()

print("\nDuplicate Records:")
print(duplicate_count)

# 3. Check invalid trip distances
invalid_distance = (df["trip_distance"] <= 0).sum()

print("\nInvalid Trip Distances:")
print(invalid_distance)

# 4. Check negative fare amounts
invalid_fare = (df["fare_amount"] < 0).sum()

print("\nNegative Fare Records:")
print(invalid_fare)

# 5. Check invalid passenger counts
invalid_passengers = (
    (df["passenger_count"] <= 0) |
    (df["passenger_count"] > 6)
).sum()

print("\nInvalid Passenger Counts:")
print(invalid_passengers)

# Identify unusual passenger counts
df["unusual_passenger_flag"] = (
    df["passenger_count"] > 6
)

print(
    "Unusual passenger counts:",
    df["unusual_passenger_flag"].sum()
)

# 6. Check incorrect trip timestamps
invalid_time = (
    df["tpep_dropoff_datetime"] <
    df["tpep_pickup_datetime"]
).sum()

print("\nInvalid Trip Timestamps:")
print(invalid_time)

# 7. Statistical summary
print("\nNumerical Data Summary:")
print(df[[
    "trip_distance",
    "passenger_count",
    "fare_amount",
    "total_amount"
]].describe())

print("\n========== ANALYSIS COMPLETED ==========")


# ----==========================================----
# STEP 5: DATA CLEANING
# ----==========================================----

print("\n========== DATA CLEANING STARTED ==========")

# 1. Remove exact duplicate records
before = len(df)
df = df.drop_duplicates()
print("Duplicates removed:", before - len(df))


# 2. Normalize datetime columns
date_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors="coerce")


# 3. Remove invalid timestamps
invalid_time = (
    df["tpep_pickup_datetime"].isna() |
    df["tpep_dropoff_datetime"].isna() |
    (df["tpep_dropoff_datetime"] <
     df["tpep_pickup_datetime"])
)

print("Invalid timestamp rows:", invalid_time.sum())

df = df.loc[~invalid_time].copy()


# 4. Remove zero or negative trip distances
invalid_distance = df["trip_distance"] <= 0

print("Invalid distances removed:", invalid_distance.sum())

df = df.loc[~invalid_distance].copy()


# 5. Handle passenger count
# Zero or negative counts are treated as unknown.
df["passenger_count_missing"] = (
    df["passenger_count"].isna() |
    (df["passenger_count"] <= 0)
)

df.loc[
    df["passenger_count"] <= 0,
    "passenger_count"
] = np.nan

# Median imputation
passenger_median = df["passenger_count"].median()

df["passenger_count"] = (
    df["passenger_count"].fillna(passenger_median)
)

print("Passenger median used:", passenger_median)


# 6. Handle unknown rate codes
df["RatecodeID"] = df["RatecodeID"].fillna(99)


# 7. Handle missing store and forward flag
df["store_and_fwd_flag"] = (
    df["store_and_fwd_flag"].fillna("U")
)


# 8. Handle missing surcharge information
# Preserve unknown values and add missing indicators.

fee_columns = [
    "congestion_surcharge",
    "Airport_fee"
]

for col in fee_columns:
    df[col + "_was_missing"] = df[col].isna()


# 9. Flag negative fare records
df["negative_fare_flag"] = df["fare_amount"] < 0

print(
    "Negative fare records preserved:",
    df["negative_fare_flag"].sum()
)


print("\n========== CLEANING COMPLETED ==========")
print("Final Dataset Shape:", df.shape)


print("\n========== FINAL VERIFICATION ==========")

print("Final Rows and Columns:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicates:")
print(df.duplicated().sum())

print("\nNegative Fare Records:")
print(df["negative_fare_flag"].sum())



# **==========================================**
# STEP 6: SAVE CLEANED DATASET
# **==========================================**

print("\n========== SAVING CLEANED DATASET ==========")

# Create output folder
output_folder = "cleaned_output"
os.makedirs(output_folder, exist_ok=True)

# Save CSV
csv_path = os.path.join(
    output_folder,
    "cleaned_yellow_tripdata_2025_01.csv"
)

df.to_csv(csv_path, index=False)
print("CSV file saved successfully!")

# Save Parquet
parquet_path = os.path.join(
    output_folder,
    "cleaned_yellow_tripdata_2025_01.parquet"
)

df.to_parquet(parquet_path, index=False)
print("Parquet file saved successfully!")

# Before and After Comparison
print("\n========== BEFORE AND AFTER COMPARISON ==========")

print("Original Rows:", original_rows)
print("Cleaned Rows:", len(df))

print("Original Columns:", original_columns)
print("Cleaned Columns:", len(df.columns))

print("Original Missing Values:", original_missing)
print("Cleaned Missing Values:", df.isnull().sum().sum())

print("Total Records Removed:", original_rows - len(df))

print("\n========== STEP 6 COMPLETED ==========")
print("Files saved in:", output_folder)


# ...........==========================================...........
# STEP 7: VERIFY SAVED DATASET
# ...........==========================================...........

print("\n========== STEP 7: DATASET VERIFICATION ==========")

# 1. Check CSV file
if os.path.exists(csv_path):

    print("\nCSV file exists!")

    print("CSV file size:",
          round(os.path.getsize(csv_path) / (1024 * 1024), 2),
          "MB")

    # Read only first five records
    csv_sample = pd.read_csv(csv_path, nrows=5)

    print("\nCSV First Five Records:")
    print(csv_sample)

else:
    print("CSV file not found!")


# 2. Check Parquet file
if os.path.exists(parquet_path):

    import pyarrow.parquet as pq

    print("\nParquet file exists!")

    print("Parquet file size:",
          round(os.path.getsize(parquet_path) / (1024 * 1024), 2),
          "MB")

    # Read metadata without loading the full dataset
    parquet_file = pq.ParquetFile(parquet_path)

    print("Parquet Total Rows:",
          parquet_file.metadata.num_rows)

    print("Parquet Total Columns:",
          parquet_file.metadata.num_columns)

else:
    print("Parquet file not found!")


print("\n========== STEP 7 COMPLETED ==========")
