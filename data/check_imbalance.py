import pandas as pd

df = pd.read_csv('variants_clean.csv')
print(f'Total: {len(df)}')
print(df['label'].value_counts().rename({1: 'Pathogenic', 0: 'Benign'}))
