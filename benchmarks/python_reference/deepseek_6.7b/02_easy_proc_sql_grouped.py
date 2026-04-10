import pandas as pd

# Read the CSV file into a DataFrame
pb_kunden_01 = pd.read_csv("pb_kunden_01.csv")

# Group by KUNDE_ALTER and calculate summary statistics
result = pb_kunden_01.groupby("KUNDE_ALTER").agg({
    "anlagevolumen": ["count", "sum"],
    "kreditvolumen": ["sum"],
    "KUNDE_ERTRAG_12M_ANTEILIG": ["sum"]
}).reset_index()

# Rename columns
result.columns = ['KUNDE_ALTER', 'anzahl_kunden', 'anlagevolumen', 'av_pro_kunde', 'kreditvolumen', 'kv_pro_kunde', 'ertrag_pro_kunde']

# Sort by KUNDE_ALTER
result = result.sort_values(by=["KUNDE_ALTER"])

# Save the result to a new CSV file
result.to_csv("pb_auswertung_01.csv", index=False)