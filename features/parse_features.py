import json
import pandas as pd
import numpy as np

def extract_score(val):
    """Handle strings, lists, dicts, None"""
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except:
            return np.nan
    if isinstance(val, list):
        # Take first value if list
        return extract_score(val[0])
    if isinstance(val, dict):
        return extract_score(val.get('score'))
    return np.nan

# Load API results
with open('api_results.json', 'r') as f:
    results = json.load(f)

# Load original sample to get labels
df = pd.read_csv('../data/sample_50k.csv', low_memory=False)
df['variant_id'] = (
    'chr' + df['Chromosome'].astype(str) + ':g.' +
    df['PositionVCF'].astype(int).astype(str) +
    df['ReferenceAlleleVCF'] + '>' + df['AlternateAlleleVCF']
)

# Parse API results into features
rows = []
for r in results:
    if 'dbnsfp' not in r:
        continue
    
    d = r['dbnsfp']
    row = {'variant_id': r['query']}
    
    # SIFT
    if 'sift' in d:
        s = d['sift']
        if isinstance(s, list):
            s = s[0]
        row['sift_score'] = extract_score(s.get('score') if isinstance(s, dict) else s)
    else:
        row['sift_score'] = np.nan
    
    # Polyphen2
    if 'polyphen2' in d and 'hdiv' in d['polyphen2']:
        p = d['polyphen2']['hdiv']
        if isinstance(p, list):
            p = p[0]
        row['polyphen2_score'] = extract_score(p.get('score') if isinstance(p, dict) else p)
    else:
        row['polyphen2_score'] = np.nan
    
    # REVEL
    if 'revel' in d:
        row['revel_score'] = extract_score(d['revel'].get('score'))
    else:
        row['revel_score'] = np.nan
    
    rows.append(row)

features_df = pd.DataFrame(rows)
print(f"Parsed {len(features_df)} variants with features")

# Check dtypes
print(f"\nData types:")
print(features_df.dtypes)

# Merge with labels
merged = features_df.merge(df[['variant_id', 'label']], on='variant_id')
print(f"\nAfter merge: {len(merged)}")
print(f"\nLabel distribution:")
print(merged['label'].value_counts())

merged.to_csv('../data/ml_ready.csv', index=False)
print("\nSaved to ../data/ml_ready.csv")
