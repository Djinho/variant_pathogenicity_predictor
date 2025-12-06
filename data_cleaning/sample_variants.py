import pandas as pd

print("Loading data...")
df = pd.read_csv('../data/snvs_grch38.csv', low_memory=False)

# Sample 25k pathogenic, 25k benign (balanced)
pathogenic = df[df['label'] == 1].sample(n=25000, random_state=42)
benign = df[df['label'] == 0].sample(n=25000, random_state=42)

sample = pd.concat([pathogenic, benign])
print(f"Sample size: {len(sample)}")
print(f"Label distribution:\n{sample['label'].value_counts()}")

sample.to_csv('../data/sample_50k.csv', index=False)
print("\nSaved to ../data/sample_50k.csv")
