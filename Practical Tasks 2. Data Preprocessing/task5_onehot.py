import pandas as pd
import os


INPUT_FILE = "task5_input.csv"
OUTPUT_PREPARED = "task5_prepared.csv"
OUTPUT_ONEHOT = "task5_onehot.csv"

# Поріг: усе, що зустрічається МЕНШЕ цього значення, буде замінено на "Other"
RARE_THRESHOLD = 2


def load_dataset(filename: str) -> pd.DataFrame:
    print(f"Завантажую файл: {filename}")

    if not os.path.exists(filename):
        raise FileNotFoundError(f"Файл {filename} не знайдено")

    df = pd.read_csv(filename)
    print("\nПочаткові дані:")
    print(df)
    return df


def replace_rare_categories(df: pd.DataFrame, column: str, threshold: int) -> pd.DataFrame:
    """
    Замінює рідкісні категорії у стовпці на "Other".
    Рідкісні — ті, що з'являються менше ніж threshold разів.
    """
    print("\nПідрахунок частоти категорій:")
    counts = df[column].value_counts()
    print(counts)

    rare_values = counts[counts < threshold].index

    print("\nРідкісні категорії, які будуть замінені на 'Other':")
    print(list(rare_values))

    df[column] = df[column].replace(rare_values, "Other")
    return df


def one_hot_encode(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Застосовує one-hot encoding до стовпця.
    """
    df_encoded = pd.get_dummies(df, columns=[column])
    return df_encoded


def main():
    print("=== TASK 5: One-Hot Encoding with Rare Category Handling ===")

    df = load_dataset(INPUT_FILE)

    # Крок 1: заміна рідкісних категорій
    df = replace_rare_categories(df, "color", RARE_THRESHOLD)
    print("\nДані після заміни рідкісних категорій:")
    print(df)

    # Крок 2: One-hot encoding
    df_encoded = one_hot_encode(df, "color")
    print("\nOne-Hot Encoded Data:")
    print(df_encoded)

    # Збереження результатів
    df.to_csv(OUTPUT_PREPARED, index=False)
    df_encoded.to_csv(OUTPUT_ONEHOT, index=False)

    print(f"\nПроміжний файл з 'Other': {OUTPUT_PREPARED}")
    print(f"Фінальний One-Hot файл: {OUTPUT_ONEHOT}")
    print("=== КІНЕЦЬ TASK 5 ===")


if __name__ == "__main__":
    main()
