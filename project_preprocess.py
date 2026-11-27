
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. File locations and settings
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

INPUT_FILE = BASE_DIR / "clash_sample_2m.parquet"
CLEAN_FILE = BASE_DIR / "clash_sample_2m_clean.parquet"

TRAIN_FILE = BASE_DIR / "training_data.csv"
TEST_FILE = BASE_DIR / "testing_data.csv"

NUM_CARDS = 176
TEST_SIZE = 0.20
CHUNK_SIZE = 25_000
RANDOM_SEED = 55


# --------------------------------------------------
# 2. Load and clean the dataset
# --------------------------------------------------

print("Loading 2-million-row sample...")

df = pd.read_parquet(INPUT_FILE)

print("Original rows:", len(df))

# Remove exact duplicate records across all 36 columns
duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().copy()

print("Exact duplicates removed:", duplicate_count)
print("Rows remaining:", len(df))


# --------------------------------------------------
# 3. Validate and sort timestamps
# --------------------------------------------------

print("\nChecking timestamps...")

df["_timestamp"] = pd.to_datetime(
    df["time"],
    utc=True,
    errors="coerce"
)

invalid_times = df["_timestamp"].isna().sum()

if invalid_times > 0:
    raise ValueError(
        f"Found {invalid_times} invalid timestamps. "
        "Check the original time column before continuing."
    )

df = df.sort_values(
    "_timestamp",
    kind="mergesort"
).reset_index(drop=True)

print("Earliest match:", df["_timestamp"].min())
print("Latest match:", df["_timestamp"].max())


# Save a cleaned, chronologically sorted copy
df.drop(columns=["_timestamp"]).to_parquet(
    CLEAN_FILE,
    index=False
)

print("Cleaned sample saved:", CLEAN_FILE.name)


# --------------------------------------------------
# 4. Create chronological training/testing split
# --------------------------------------------------

split_index = int(len(df) * (1 - TEST_SIZE))

# Use a timestamp cutoff so matches with the same
# timestamp are not split between training and testing.
cutoff_time = df.loc[split_index, "_timestamp"]

train_df = df[df["_timestamp"] < cutoff_time].copy()
test_df = df[df["_timestamp"] >= cutoff_time].copy()

print("\nChronological split:")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Training ends before:", cutoff_time)
print("Testing starts at:", cutoff_time)

print(
    "Actual training percentage:",
    round(len(train_df) / len(df) * 100, 2),
    "%"
)

print(
    "Actual testing percentage:",
    round(len(test_df) / len(df) * 100, 2),
    "%"
)


# --------------------------------------------------
# 5. Set a consistent game-mode encoding
# --------------------------------------------------

game_modes = sorted(df["game_mode"].dropna().unique())

if df["game_mode"].isna().any():
    raise ValueError("Missing game mode values were found.")

print("\nGame modes:", game_modes)
print("Number of game modes:", len(game_modes))


# --------------------------------------------------
# 6. Get card and level column names
# --------------------------------------------------

winner_cards = [f"winner_card_{i}" for i in range(8)]
loser_cards = [f"loser_card_{i}" for i in range(8)]

winner_levels = [f"winner_card_{i}_level" for i in range(8)]
loser_levels = [f"loser_card_{i}_level" for i in range(8)]


# --------------------------------------------------
# 7. Convert each deck into card features
# --------------------------------------------------

def create_deck_features(card_ids, card_levels):

    num_matches = len(card_ids)

    # One feature for each possible card
    presence = np.zeros(
        (num_matches, NUM_CARDS),
        dtype=np.uint8
    )

    levels = np.zeros(
        (num_matches, NUM_CARDS),
        dtype=np.uint8
    )

    rows = np.arange(num_matches)

    presence[rows[:, None], card_ids] = 1
    levels[rows[:, None], card_ids] = card_levels

    return presence, levels


# --------------------------------------------------
# 8. Process data in manageable batches
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)


def process_and_save(data, output_file):

    if output_file.exists():
        output_file.unlink()

    total_rows = len(data)
    rows_processed = 0

    for start in range(0, total_rows, CHUNK_SIZE):

        chunk = data.iloc[start:start + CHUNK_SIZE]

        # Extract card IDs and levels
        winner_card_ids = chunk[winner_cards].to_numpy(
            dtype=np.int64
        )

        loser_card_ids = chunk[loser_cards].to_numpy(
            dtype=np.int64
        )

        winner_card_levels = chunk[winner_levels].to_numpy(
            dtype=np.int64
        )

        loser_card_levels = chunk[loser_levels].to_numpy(
            dtype=np.int64
        )

        # Validate card IDs and levels
        if (
            (winner_card_ids < 0).any()
            or (winner_card_ids >= NUM_CARDS).any()
            or (loser_card_ids < 0).any()
            or (loser_card_ids >= NUM_CARDS).any()
        ):
            raise ValueError("Invalid card ID found.")

        if (
            (winner_card_levels < 1).any()
            or (winner_card_levels > 16).any()
            or (loser_card_levels < 1).any()
            or (loser_card_levels > 16).any()
        ):
            raise ValueError("Invalid card level found.")

        # Create winner and loser deck features
        winner_presence, winner_level_features = create_deck_features(
            winner_card_ids,
            winner_card_levels
        )

        loser_presence, loser_level_features = create_deck_features(
            loser_card_ids,
            loser_card_levels
        )

        # Randomly assign the original winner/loser
        # to Player A or Player B
        swap = rng.random(len(chunk)) < 0.5

        player_a_presence = np.where(
            swap[:, None],
            loser_presence,
            winner_presence
        )

        player_a_levels = np.where(
            swap[:, None],
            loser_level_features,
            winner_level_features
        )

        player_b_presence = np.where(
            swap[:, None],
            winner_presence,
            loser_presence
        )

        player_b_levels = np.where(
            swap[:, None],
            winner_level_features,
            loser_level_features
        )

        # Encode game mode using the same columns
        # for both training and testing data
        mode_features = pd.get_dummies(
            chunk["game_mode"],
            dtype=np.uint8
        ).reindex(
            columns=game_modes,
            fill_value=0
        ).to_numpy(dtype=np.uint8)

        # Combine all features
        X = np.concatenate(
            [
                player_a_presence,
                player_a_levels,
                player_b_presence,
                player_b_levels,
                mode_features
            ],
            axis=1
        )

        # Target: 1 if Player A wins, 0 if Player B wins
        y = (~swap).astype(np.uint8)

        # Create feature column names
        if start == 0:
            feature_names = (
                [f"player_a_card_{i}" for i in range(NUM_CARDS)]
                + [f"player_a_level_{i}" for i in range(NUM_CARDS)]
                + [f"player_b_card_{i}" for i in range(NUM_CARDS)]
                + [f"player_b_level_{i}" for i in range(NUM_CARDS)]
                + [f"game_mode_{mode}" for mode in game_modes]
            )

        # Prepare this batch for CSV output
        output_df = pd.DataFrame(
            X,
            columns=feature_names
        )

        output_df["target"] = y

        # Write the batch to CSV
        output_df.to_csv(
            output_file,
            mode="a",
            index=False,
            header=(start == 0)
        )

        rows_processed += len(chunk)

        print(
            f"Processed {rows_processed:,} / {total_rows:,} rows"
        )

        del X, output_df

    print("Saved:", output_file.name)


# --------------------------------------------------
# 9. Create training and testing CSV files
# --------------------------------------------------

print("\nCreating training data...")

process_and_save(
    train_df,
    TRAIN_FILE
)

print("\nCreating testing data...")

process_and_save(
    test_df,
    TEST_FILE
)


# --------------------------------------------------
# 10. Final summary
# --------------------------------------------------

print("\nPreprocessing complete.")

print("Cleaned sample:", CLEAN_FILE.name)
print("Training file:", TRAIN_FILE.name)
print("Testing file:", TEST_FILE.name)

print("\nFeature count:", 4 * NUM_CARDS + len(game_modes))
print("Total columns including target:", 4 * NUM_CARDS + len(game_modes) + 1)

print("\nFinal row counts:")
print("Training:", len(train_df))
print("Testing:", len(test_df))
