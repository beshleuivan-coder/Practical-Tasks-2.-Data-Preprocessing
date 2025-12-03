import pandas as pd
import os

INPUT_FILE = "task4_input.csv"
OUTPUT_FILE = "task4_bmi_output.csv"


def load_dataset(filename: str = INPUT_FILE) -> pd.DataFrame:
    print(f"Завантажую файл: {filename}")

    if not os.path.exists(filename):
        raise FileNotFoundError(f"Файл {filename} не знайдено")

    df = pd.read_csv(filename)
    print("\nПочаткові дані:")
    print(df)
    return df


def calculate_bmi(df: pd.DataFrame) -> pd.DataFrame:
   
    if "height" not in df.columns or "weight" not in df.columns:
        raise KeyError("У датасеті мають бути колонки 'height' і 'weight'")

    # Переводимо зріст у метри
    height_m = df["height"] / 100.0

    df["BMI"] = df["weight"] / (height_m ** 2)

    return df


def categorize_bmi(df: pd.DataFrame) -> pd.DataFrame:
 
    def bmi_to_category(bmi: float) -> str:
        if bmi < 18.5:
            return "Underweight"
        elif bmi < 25:
            return "Normal weight"
        elif bmi < 30:
            return "Overweight"
        else:
            return "Obese"

    if "BMI" not in df.columns:
        raise KeyError("Спочатку потрібно обчислити колонку 'BMI'")

    df["Category"] = df["BMI"].apply(bmi_to_category)
    return df


def main():
    print("=== TASK 4: BMI Calculation & Categorization ===")

    df = load_dataset()

    df = calculate_bmi(df)

    df = categorize_bmi(df)

    print("\nДані після додавання BMI та Category:")
    print(df)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nРезультат збережено у файл: {OUTPUT_FILE}")
    print("=== КІНЕЦЬ TASK 4 ===")


if __name__ == "__main__":
    main()
