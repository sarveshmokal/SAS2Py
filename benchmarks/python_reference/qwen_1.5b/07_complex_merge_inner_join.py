import pandas as pd

---------------------------------------------------------------
# Merge kunden_03 with x_temp_acxiom_testdaten
# ---------------------------------------------------------------

# Load existing datasets
kunden_03 = pd.read_csv(f'kunden_03.csv')
x_temp_acxiom_testdaten = pd.read_csv(f'x_temp_acxiom_testdaten.csv')

# Ensure columns match exactly for merge
kunden_03['kgs22_acxiom'] = kunden_03['kgs22_acxiom'].astype(str)

# Perform left join on kgs22_acxiom
merged_kunden = pd.merge(kunden_03, 
                          x_temp_acxiom_testdaten, 
                          on='kgs22_acxiom', 
                          how='left')

# Filter rows where both tables have matching kgs22_acxiom
final_kunden = merged_kunden[merged_kunden['kgs22_acxiom_x'].notna()]

# Save output
final_kunden.to_csv('kunden_04.csv', index=False)