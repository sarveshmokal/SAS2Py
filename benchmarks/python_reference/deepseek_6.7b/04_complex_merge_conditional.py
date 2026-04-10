import pandas as pd

# Read data files
ar_v_ar_ar_filialkunde_hist = pd.read_csv("ar.v_ar_ar_filialkunde_hist", sep="\t")
kfrm_basis_d9_202504 = pd.read_csv("kfrm_basis_d9_202504", sep="\t")

# Filter AR data based on month ID
ar_v_ar_ar_filialkunde_hist = ar_v_ar_ar_filialkunde_hist[(ar_v_ar_ar_filialkunde_hist["MONAT_ID"] == 202504)]

# Rename columns
ar_v_ar_ar_filialkunde_hist = ar_v_ar_ar_filialkunde_hist.rename(columns={"BESTANDSFILIALNUMMER": "FIL", "KUNDENSTAMMNUMMER": "KDNR", "PARTNER_ID": "PARTNER_ID_MASTER"})

# Keep relevant columns
ar_v_ar_ar_filialkunde_hist = ar_v_ar_ar_filialkunde_hist[["FIL", "KDNR", "PARTNER_ID_MASTER", "A_S_GBM", "MONAT_ID", "A_E_GEOSTATUS"]]

# Merge AR and KFRM data
result = pd.merge(ar_v_ar_ar_filialkunde_hist, kfrm_basis_d9_202504, how="left", left_on=["FIL", "KDNR"], right_on=["FIL", "KDNR"])

# Apply conditions
target_values = ["P1", "P2", "50", "51", "52", "55", "56"]
result["TARGET"] = result["GB_SUB"].apply(lambda x: x if x in target_values else None)
result = result[~result["TARGET"].isna() & ~result["PARTNER_ID_MASTER"].isna()]

# Save output file
result.to_csv("kunden_01.txt", sep="\t", index=False)