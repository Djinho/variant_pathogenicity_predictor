import pandas as pd
import requests
import time

# Load sample
df = pd.read_csv('../data/sample_50k.csv', low_memory=False)

# Build variant IDs (format: chr:posRef>Alt)
df['variant_id'] = (
    'chr' + df['Chromosome'].astype(str) + ':g.' +
    df['PositionVCF'].astype(int).astype(str) +
    df['ReferenceAlleleVCF'] + '>' + df['AlternateAlleleVCF']
)

print(f"Example variant ID: {df['variant_id'].iloc[0]}")
print(f"Total variants: {len(df)}")

# Query API in batches (1000 at a time)
def query_myvariant(variant_ids):
    url = "https://myvariant.info/v1/variant"
    results = []
    
    for i in range(0, len(variant_ids), 1000):
        batch = variant_ids[i:i+1000]
        response = requests.post(url, data={
            'ids': ','.join(batch),
            'fields': 'dbnsfp.sift,dbnsfp.polyphen2,dbnsfp.revel,dbnsfp.cadd,dbnsfp.gnomad_af'
        })
        results.extend(response.json())
        print(f"Processed {min(i+1000, len(variant_ids))}/{len(variant_ids)}")
        time.sleep(0.5)  # Be nice to the API
    
    return results

print("\nQuerying API (this will take ~30 mins)...")
results = query_myvariant(df['variant_id'].tolist())

# Save raw results
import json
with open('api_results.json', 'w') as f:
    json.dump(results, f)

print("Saved api_results.json")
