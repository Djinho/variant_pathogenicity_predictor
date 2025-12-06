import pandas as pd

print("Loading data...")
df = pd.read_csv('../data/variants_clean.csv', low_memory=False)
print(f"Starting with: {len(df)} variants")

# 1. Keep only single nucleotide variants
df = df[df['Type'] == 'single nucleotide variant']
print(f"After SNV filter: {len(df)}")

# 2. Keep only GRCh38 (current genome build)
df = df[df['Assembly'] == 'GRCh38']
print(f"After GRCh38 filter: {len(df)}")

# 3. Keep only the columns we need
cols_to_keep = [
    'GeneSymbol',
    'Chromosome', 
    'PositionVCF',
    'ReferenceAlleleVCF',
    'AlternateAlleleVCF',
    'ClinicalSignificance',
    'ReviewStatus',
    'label'
]
df = df[cols_to_keep]

# 4. Drop any rows with missing positions
df = df.dropna(subset=['Chromosome', 'PositionVCF'])
print(f"After dropping missing positions: {len(df)}")

print(f"\nLabel distribution:")
print(df['label'].value_counts().rename({1: 'Pathogenic', 0: 'Benign'}))

# Save
df.to_csv('../data/snvs_grch38.csv', index=False)
print(f"\nSaved to ../data/snvs_grch38.csv")
