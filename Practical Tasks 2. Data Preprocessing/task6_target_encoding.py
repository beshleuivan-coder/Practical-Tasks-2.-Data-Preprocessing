import pandas as pd
import os

INPUT_FILE = "task6_input.csv"
OUTPUT_FILE = "task6_target_encoded.csv"

# параметр згладжування (чим більший, тим сильніше тягне до глобального середнього)
SMOOTHING_M = 5


def load_dataset(filename: str = INPUT_FILE) -> pd.DataFrame:
    print(f"Завантажую файл: {filename}")

    if not os.path.exists(filename):
        raise FileNotFoundError(f"Файл {filename} не знайдено")

    df = pd.read_csv(filename)
    print("\nПочаткові дані:")
    print(df)
    return df


def target_encode_with_smoothing(
    df: pd.DataFrame,
    cat_col: str,
    target_col: str,
    m: float = SMOOTHING_M,
) -> pd.DataFrame:
    """
    Виконує target encoding з згладжуванням для колонки cat_col відносно target_col.

    Формула:
    encoded = (mean_cat * n + global_mean * m) / (n + m)
    """

    if cat_col not in df.columns:
        raise KeyError(f"У датасеті немає колонки '{cat_col}'")
    if target_col not in df.columns:
        raise KeyError(f"У датасеті немає колонки '{target_col}'")

    # 1. Загальне середнє по target
    global_mean = df[target_col].mean()
    print(f"\nГлобальне середнє target (global_mean): {global_mean}")

    # 2. Групування по категорії: середнє та кількість
    stats = (
        df.groupby(cat_col)[target_col]
        .agg(["mean", "count"])
        .rename(columns={"mean": "mean_target", "count": "count"})
    )

    print("\nСтатистика по категоріях (mean, count):")
    print(stats)

    # 3. Застосовуємо формулу згладжування
    stats["encoded"] = (stats["mean_target"] * stats["count"] + global_mean * m) / (
        stats["count"] + m
    )

    print("\nТабличка з encoded значеннями:")
    print(stats[["encoded"]])

    # 4. Мапимо назад у датафрейм
    df[f"{cat_col}_te"] = df[cat_col].map(stats["encoded"])

    return df


def main():
    print("=== TASK 6: Target Encoding with Smoothing ===")

    df = load_dataset()

    df_encoded = target_encode_with_smoothing(
        df, cat_col="color", target_col="target", m=SMOOTHING_M
    )

    print("\nДані після target encoding:")
    print(df_encoded)

    # Зберігаємо результат
    df_encoded.to_csv(OUTPUT_FILE, index=False)
    print(f"\nРезультат збережено у файл: {OUTPUT_FILE}")
    print("=== КІНЕЦЬ TASK 6 ===")


if __name__ == "__main__":
    main()
