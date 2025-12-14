import pandas as pd

INPUT_FILE = "nq_ratio_0.65.tsv"   # file gốc
OUTPUT_FILE = "nq_ratio_0.65_500.tsv"  # file sau khi cắt
SEP = "\t"               # nếu CSV thì đổi thành ","
NUM_ROWS = 500          # số dòng muốn giữ

def truncate_random(input_file, output_file, sep="\t", num_rows=1000):
    print(f"Reading: {input_file}")
    df = pd.read_csv(input_file, sep=sep)

    if len(df) <= num_rows:
        print(f"File chỉ có {len(df)} dòng < {num_rows}. Không cần cắt.")
        df.to_csv(output_file, sep=sep, index=False)
        return

    df_small = df.sample(n=num_rows, random_state=42).reset_index(drop=True)

    print(f"Saving to: {output_file}")
    df_small.to_csv(output_file, sep=sep, index=False)
    print(f"Done! File mới có {len(df_small)} dòng.")

if __name__ == "__main__":
    truncate_random(INPUT_FILE, OUTPUT_FILE, SEP, NUM_ROWS)
