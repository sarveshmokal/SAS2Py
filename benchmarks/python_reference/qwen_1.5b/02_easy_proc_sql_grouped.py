import pandas as pd

(Using pandas for groupby and aggregation)

pb_kunden_01 = pd.read_csv('pb_kunden_01.csv')

# Convert date columns to datetime if necessary
pb_kunden_01['KUNDENALTER'] = pd.to_datetime(pb_kunden_01['KUNDENALTER'])
pb_kunden_01['ANLAGEVOLUMEN'] = pd.to_numeric(pb_kunden_01['ANLAGEVOLUMEN'], errors='coerce')
pb_kunden_01['KRITREDITVOLUMEN'] = pd.to_numeric(pb_kunden_01['KRITREDITVOLUMEN'], errors='coerce')
pb_kunden_01['KUNDE_ERTRAG_12M_ANTEILIG'] = pd.to_numeric(pb_kunden_01['KUNDE_ERTRAG_12M_ANTEILIG'], errors='coerce')

# 1. Filter the data (Where clause)
# "where mm_vermutet = 1 and beginn_partner >= '01oct2025'd"
mask = (pb_kunden_01['MM_VERMUTET'] == 1) & (pb_kunden_01['BEGINN_PARTNER'].dt >= '2025-10-01')
df_filtered = pb_kunden_01[mask]

# 2. Group by KUNDE_ALTER and aggregate
agg_dict = {
    'KUNDENALTER': 'first',
    'ANLAGEVOLUMEN': 'sum',
    'KRITREDITVOLUMEN': 'sum',
    'KUNDE_ERTRAG_12M_ANTEILIG': 'sum',
}
pb_auswertung_01 = df_filtered.groupby('KUNDENALTER').agg(agg_dict).reset_index()

# 3. Calculate average values
pb_auswertung_01['AV_PRO_KUNDE'] = pb_auswertung_01['ANLAGEVOLUMEN'] / pb_auswertung_01['COUNT(*)']
pb_auswertung_01['KV_PRO_KUNDE'] = pb_auswertung_01['KRITREDITVOLUMEN'] / pb_auswertung_01['COUNT(*)']
pb_auswertung_01['ERTRAG_PRO_KUNDE'] = pb_auswertung_01['KUNDE_ERTRAG_12M_ANTEILIG'] / pb_auswertung_01['COUNT(*)']

# 4. Sort by KUNDE_ALTER
pb_auswertung_01 = pb_auswertung_01.sort_values(by='KUNDENALTER')

# Output to CSV
pb_auswertung_01.to_csv('pb_auswertung_01.csv', index=False)