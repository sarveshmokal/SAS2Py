import pandas as pd
import numpy as np

(Assuming ar.v_ar_ar_filialkunde_hist is already loaded as df_kunden_hist)
df_kunden_hist = pd.read_csv('ar.v_ar_ar_filialkunde_hist.csv')

# Filter by month
df_kunden_hist_filtered = df_kunden_hist[
    (df_kunden_hist['monat_id'] == 202504)
].copy()

# Rename columns
df_kunden_hist_filtered = df_kunden_hist_filtered.rename(
    columns={
        'bestandsfilialnummer': 'fil',
        'kundenstammnummer': 'kdnr',
        'partner_id': 'partner_id',
        'A_S_GBM': 'A_S_GBM',
        'monat_id': 'monat_id',
        'A_E_GEOSTATUS': 'A_E_GEOSTATUS'
    }
)

# Merge with Kfrm_basis_d9_202504
df_kunden_01 = pd.merge(
    df_kunden_hist_filtered,
    kupo.Kfrm_basis_d9_202504[['fil', 'kdnr', 'PARTNER_ID_MASTER', 'gb_sub']],
    on=['fil', 'kdnr'],
    how='left'
)

# Target selection
df_kunden_01['target'] = np.where(df_kunden_01['gb_sub'].isin(["P1", "P2"]), df_kunden_01['gb_sub'], "")
df_kunden_01['target'] = np.where(df_kunden_01['A_S_GBM'].isin(["50", "51", "52", "55", "56"]), "WM", df_kunden_01['target'])

# Filter out rows where target is empty or partner_id is NaN
df_kunden_01 = df_kunden_01[
    (df_kunden_01['target'] != "") & (df_kunden_01['partner_id'].notna())
]

# Save to CSV
df_kunden_01.to_csv('kunden_01.csv', index=False)