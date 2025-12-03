import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
import os


INPUT_FILE = "task3_input.csv"

OUTPUT_MINMAX = "task3_minmax.csv"
OUTPUT_STANDARD = "task3_standard.csv"
OUTPUT_ROBUST = "task3_robust.csv"


def load_dataset(filename: str = INPUT_FILE) -> pd.DataFrame:
    print(f"Завантажую файл: {filename}")

    if not os.path.exists(filename):
        raise FileNotFoundError(f"Файл {filename} не знайдено")

    # Пробуємо спочатку UTF-8, якщо ні — Windows-1251 (cp1251)
    try:
        df = pd.read_csv(filename)
    except UnicodeDecodeError:
        print("⚠ Не вдалося прочитати як UTF-8, пробую encoding='cp1251'...")
        df = pd.read_csv(filename, encoding="cp1251")

    print("\nПочаткові дані:")
    print(df)
    return df


def min_max_scaling(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Min-Max Scaling ---")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)
    return pd.DataFrame(scaled, columns=df.columns)


def z_score_normalization(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Z-Score Normalization (StandardScaler) ---")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)
    return pd.DataFrame(scaled, columns=df.columns)


def robust_scaling(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Robust Scaling ---")
    scaler = RobustScaler()
    scaled = scaler.fit_transform(df)
    return pd.DataFrame(scaled, columns=df.columns)


def save_to_csv(df: pd.DataFrame, filename: str):
    df.to_csv(filename, index=False)
    print(f"Збережено: {filename}")


def main():
    print("=== TASK 3: Data Scaling ===")

    df = load_dataset()

    # 1. Min-Max Scaling
    minmax_df = min_max_scaling(df)
    print(minmax_df)
    save_to_csv(minmax_df, OUTPUT_MINMAX)

    # 2. Z-score (StandardScaler)
    standard_df = z_score_normalization(df)
    print(standard_df)
    save_to_csv(standard_df, OUTPUT_STANDARD)

    # 3. Robust Scaling
    robust_df = robust_scaling(df)
    print(robust_df)
    save_to_csv(robust_df, OUTPUT_ROBUST)



if __name__ == "__main__":
    main()
