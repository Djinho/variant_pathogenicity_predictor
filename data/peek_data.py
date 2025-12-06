import pandas as pd

df = pd.read_csv('snvs_grch38.csv', nrows=100)

# Save a small sample you can open in browser/Excel
df.to_csv('sample_100.csv', index=False)

print("Saved sample_100.csv - download and open it!")
print(f"\nFirst 5 rows:")
print(df[['GeneSymbol', 'Chromosome', 'PositionVCF', 'ReferenceAlleleVCF', 'AlternateAlleleVCF', 'label']].head())
