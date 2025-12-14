import pandas as pd
from collections import Counter

# Đọc file TSV
file_path = "nq_ratio_0.6.tsv"
df = pd.read_csv(file_path, sep="\t")

# Đếm số lượng giá trị 0 và 1 trong cột "Context_Relevance_Label"
counts = df["Context_Relevance_Label"].value_counts().sort_index()

print(f"Số lượng giá trị 0: {counts.get(0, 0)}")
print(f"Số lượng giá trị 1: {counts.get(1, 0)}")