import pandas as pd

# Function to remove duplicates based on partner_id, keeping first occurrence
def keep_first_occurrence(df):
    """Keep first occurrence per partner_id"""
    return df.sort_values(by='partner_id').drop_duplicates(subset='partner_id', keep='first').reset_index(drop=True)

# Read dataset
pb_kunden_01_base = pd.read_csv('pb_kunden_01.csv')

# Apply function to remove duplicates
pb_kunden_01 = keep_first_occurrence(pb_kunden_01_base)

# Add new columns based on existing ones
pb_kunden_01['anlagevolumen'] = pb_kunden_01['anlagevolumen'].fillna(0).astype(float)
pb_kunden_01['kreditvolumen'] = pb_kunden_01['kreditvolumen'].fillna(0).astype(float)
pb_kunden_01['KUNDE_ERTRAG_12M_ANTEILIG'] = pb_kunden_01['KUNDE_ERTRAG_12M_ANTEILIG'].fillna(0).astype(float)

# Reorder columns for consistency
cols = ['partner_id', 'name', 'address1', 'address2', 'city','state', 'zip', 'phone', 'email', 'anlagevolumen', 'kreditvolumen