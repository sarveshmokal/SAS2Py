import pandas as pd

(Assuming pb_kunden_01 is already loaded into df)
pb_kunden_01 = pd.read_csv('pb_kunden_01.csv')

# Filter data
filtered_df = pb_kunden_01[
    (pb_kunden_01['mm_vermutet'] == 1) &
    (pb_kunden_01['BEGINN_PARTNER'] >= '2025-10-01')
]

# Calculate summary statistics
summary_stats = filtered_df.groupby(['KUNDE_ERTRAG_12M_ANTEILIG']).agg({
    'anzahl_kunden': 'size',
    'anlagevolumen': ['sum', 'mean'],
    'kreditvolumen': ['sum', 'mean']
}).reset_index()

summary_stats.columns = [
    'ertrag_rol',
    'anzahl_kunden',
    'anlagevolumen_sum',
    'anlagevolumen_mean',
    'kreditvolumen_sum',
    'kreditvolumen_mean'
]

# Rename columns for consistency
summary_stats.rename(columns={
    'anzahl_kunden': 'anzahl_kunden',
    'anlagevolumen_sum': 'anlagevolumen',
    'anlagevolumen_mean': 'av_pro_kunde',
    'kreditvolumen_sum': 'kreditvolumen',
    'kreditvolumen_mean': 'kv_pro_kunde'
}, inplace=True)

# Add total row
total_row = summary_stats.sum().to_frame(name='ertrag_rol').T
summary_stats = pd.concat([summary_stats, total_row], ignore_index=True)

# Output to CSV
summary_stats.to_csv('pb_auswertung_02.csv', index=False)