import pandas as pd

# Define which labels we want
PATHOGENIC_LABELS = [
    'Pathogenic',
    'Likely pathogenic',
    'Pathogenic/Likely pathogenic'
]

BENIGN_LABELS = [
    'Benign',
    'Likely benign',
    'Benign/Likely benign'
]

# Process in chunks (avoids memory crash)
chunks = pd.read_csv(
    "../data/variant_summary.txt",
    sep='\t',
    low_memory=False,
    chunksize=100000  # 100k rows at a time
)

filtered_chunks = []

for i, chunk in enumerate(chunks):
    # Keep only pathogenic or benign
    mask = chunk['ClinicalSignificance'].isin(PATHOGENIC_LABELS + BENIGN_LABELS)
    filtered = chunk[mask].copy()
    
    # Create clean binary label
    filtered['label'] = filtered['ClinicalSignificance'].isin(PATHOGENIC_LABELS).astype(int)
    
    filtered_chunks.append(filtered)
    print(f"Processed chunk {i+1}, kept {len(filtered)} variants")

# Combine all chunks
df = pd.concat(filtered_chunks, ignore_index=True)

print(f"\n=== Final Dataset ===")
print(f"Total variants: {len(df)}")
print(f"\nLabel distribution:")
print(df['label'].value_counts().rename({1: 'Pathogenic', 0: 'Benign'}))

# Save it
df.to_csv("../data/variants_clean.csv", index=False)
print(f"\nSaved to ../data/variants_clean.csv")
