import pandas as pd

df = pd.read_csv('sri_lanka_flood_risk_dataset_25000.csv')

# Filter for Eastern Province (Batticaloa, Ampara, Trincomalee)
eastern_districts = ['Batticaloa', 'Ampara', 'Trincomalee']
df_eastern = df[df['district'].isin(eastern_districts)]

print(f"Eastern SL samples: {len(df_eastern)}")