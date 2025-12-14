import pandas as pd

INPUT_FILE = "nq_ratio_0.6_cv.tsv"     # File gốc
OUTPUT_FILE = "nq_ratio_0.6_cv_filtered.tsv"   # File sau khi lọc
SEP = "\t"                               # CSV thì đổi thành ","
LABEL_COLUMN = "Context_Relevance_Label" # Tên cột label cần lọc NaN

def filter_nan(input_file, output_file, sep="\t", label_col="Label"):
    print(f"Reading: {input_file}")
    df = pd.read_csv(input_file, sep=sep)

    # In thông tin ban đầu
    total_rows = len(df)
    nan_rows = df[label_col].isna().sum()
    print(f"Tổng số dòng: {total_rows}")
    print(f"Số dòng có NaN ở cột '{label_col}': {nan_rows}")

    # Lọc bỏ NaN
    df_filtered = df.dropna(subset=[label_col]).reset_index(drop=True)

    print(f"Số dòng sau khi lọc: {len(df_filtered)}")

    print(f"Saving to: {output_file}")
    df_filtered.to_csv(output_file, sep=sep, index=False)

    print("Done! File mới không còn dòng NaN ở label.")

if __name__ == "__main__":
    filter_nan(INPUT_FILE, OUTPUT_FILE, SEP, LABEL_COLUMN)
