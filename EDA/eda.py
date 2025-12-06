import pandas as pd

# DON'T load the whole 3.6GB file - just sample it
df = pd.read_csv("../data/variant_summary.txt", sep='\t', nrows=1000)

print(f"Shape: {df.shape}")
print(f"\nColumns:\n{df.columns.tolist()}")
print(f"\nLabel distribution:")
print(df['ClinicalSignificance'].value_counts())
