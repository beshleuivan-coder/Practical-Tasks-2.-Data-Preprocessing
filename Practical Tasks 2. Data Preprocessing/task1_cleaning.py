import pandas as pd


INPUT_FILE = "task1_input.csv"      # сюди покладеш вхідні дані
OUTPUT_FILE = "task1_cleaned.csv"   # сюди збережеться очищений датасет


def load_dataset(filename: str = INPUT_FILE) -> pd.DataFrame:
    """
    Завантажити датасет з CSV.
    """
    df = pd.read_csv(filename)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Видалити повністю дубліковані рядки.
    """
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"Видалено дублікатів: {before - after}")
    return df


def drop_rows_with_too_many_missing(df: pd.DataFrame, max_missing_ratio: float = 0.5) -> pd.DataFrame:
    """
    Видалити рядки, в яких більше ніж 50% (за замовчуванням) значень відсутні.

    max_missing_ratio = 0.5 означає:
    - якщо >50% значень у рядку NaN → рядок видаляється
    - рядки з <=50% пропусків залишаються
    """
    n_cols = df.shape[1]

    # мінімальна кількість НЕпорожніх значень, щоб рядок залишився
    # треба: non_na >= 50% колонок → thresh = ceil(0.5 * n_cols)
    min_non_na = int((max_missing_ratio * n_cols) + 0.9999999)

    before = len(df)
    df = df.dropna(thresh=min_non_na)
    after = len(df)

    print(f"Видалено рядків з > {int(max_missing_ratio * 100)}% пропусків: {before - after}")
    return df


def main():
    # 1. Завантажити дані
    print(f"Завантажую дані з {INPUT_FILE}...")
    df = load_dataset()

    print(f"Початкова кількість рядків: {len(df)}")

    # 2. Видалити дублікати
    df = remove_duplicates(df)

    # 3. Видалити рядки з >50% пропусків
    df = drop_rows_with_too_many_missing(df, max_missing_ratio=0.5)

    print(f"Кінцева кількість рядків: {len(df)}")

    # 4. Зберегти результат
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Очищений датасет збережено у {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
