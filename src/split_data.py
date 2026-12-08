"""STTN 327 group's 80:20 train/test split.

"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INPUT_FILE = DATA_DIR / "Cleaned_Matric_Data_Fully_Complete.xlsx"
TRAIN_FILE = DATA_DIR / "train_set.xlsx"
TEST_FILE = DATA_DIR / "test_set.xlsx"


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Add a cleaned dataset "
            "to the data/ folder before running this script."
        )

    df = pd.read_excel(INPUT_FILE)
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, shuffle=True
    )

    print(f"Full dataset: {df.shape}")
    print(f"Train set:    {train_df.shape} ({len(train_df) / len(df):.1%})")
    print(f"Test set:     {test_df.shape} ({len(test_df) / len(df):.1%})")

    train_df.to_excel(TRAIN_FILE, index=False)
    test_df.to_excel(TEST_FILE, index=False)
    print(f"Saved training data to: {TRAIN_FILE}")
    print(f"Saved testing data to:  {TEST_FILE}")


if __name__ == "__main__":
    main()
