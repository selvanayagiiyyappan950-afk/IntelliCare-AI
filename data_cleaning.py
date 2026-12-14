
import pandas as pd

def clean_data(df):

    print("===== DATA CLEANING STARTED =====")

    # Keep original dataset safe
    df = df.copy()

    # Clean column names
    df.columns = df.columns.str.strip()

    # Remove completely empty rows and columns
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    # Remove duplicate records
    df = df.drop_duplicates()

    print("\nCleaning Completed!")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nMissing Values:")
    print(df.isnull().sum())

    return df


if __name__ == "__main__":

    data = pd.read_csv("train.csv")

    cleaned_data = clean_data(data)

    cleaned_data.to_csv("cleaned_train.csv", index=False)

    print("\nCleaned dataset saved successfully!")
