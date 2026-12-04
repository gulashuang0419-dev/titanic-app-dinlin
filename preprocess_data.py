"""載入 Seaborn Titanic 資料、清理與編碼後輸出 CSV。"""
from pathlib import Path

import seaborn as sns


def build_dataset(output_path=None):
    """清理內建資料集並輸出 CSV，回傳處理後的資料。"""
    if output_path is None:
        output_path = Path(__file__).with_name("titanic_cleaned.csv")
    output_path = Path(output_path)

    # 使用 Seaborn 內建 Titanic 資料集，僅保留模型使用的欄位。
    df = sns.load_dataset("titanic")
    df = df[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].copy()
    df = df.dropna(subset=["survived"])

    # 以中位數補上數值缺值，以最常見港口補上登船港口缺值。
    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode().iloc[0])

    # 類別欄位轉成固定數值編碼，與網頁表單的編碼一致。
    df["sex"] = df["sex"].map({"female": 0, "male": 1}).astype(int)
    df["embarked"] = df["embarked"].map({"S": 0, "C": 1, "Q": 2}).astype(int)
    df["survived"] = df["survived"].astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    cleaned = build_dataset()
    print(f"已輸出 {len(cleaned)} 筆資料至 titanic_cleaned.csv")
