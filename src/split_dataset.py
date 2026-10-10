import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# ==============================
# Paths
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "metadata" / "selected_species_metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "metadata"

TRAIN_FILE = OUTPUT_DIR / "train_metadata.csv"
VAL_FILE = OUTPUT_DIR / "val_metadata.csv"
TEST_FILE = OUTPUT_DIR / "test_metadata.csv"

# ==============================
# Configuration
# ==============================

RANDOM_SEED = 42

# ==============================
# Load metadata
# ==============================

df = pd.read_csv(INPUT_FILE)

print("Total recordings:", len(df))
print("Total species:", df["primary_label"].nunique())

# ==============================
# First split:
# 70% Train
# 30% Temporary
# ==============================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["primary_label"],
    random_state=RANDOM_SEED
)

# ==============================
# Second split:
# 15% Validation
# 15% Test
#
# temp = 30%
# Half of temp = 15% total
# ==============================

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["primary_label"],
    random_state=RANDOM_SEED
)

# ==============================
# Save files
# ==============================

train_df.to_csv(TRAIN_FILE, index=False)
val_df.to_csv(VAL_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

# ==============================
# Print results
# ==============================

print("\nDataset split completed successfully.")

print("\nRecording counts:")
print("Train      :", len(train_df))
print("Validation :", len(val_df))
print("Test       :", len(test_df))
print("Total      :", len(train_df) + len(val_df) + len(test_df))

print("\nFiles created:")
print(TRAIN_FILE)
print(VAL_FILE)
print(TEST_FILE)