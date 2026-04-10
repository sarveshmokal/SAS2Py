import pandas as pd

# Read in the dataset
df = pd.read_csv("kunden_01.csv")

# Group by partner_id and aggregate on maximum values for target and A_E_GEOSTATUS
result = df.groupby("partner_id").agg({"target": "max", "A_E_GEOSTATUS": "max"})

# Reset index to get partner_id back as a column
result = result.reset_index()

# Sort by partner_id
result = result.sort_values(by="partner_id")

# Write the output to a new CSV file
result.to_csv("kunden_02.csv", index=False)