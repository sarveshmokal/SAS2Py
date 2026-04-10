import pandas as pd

# SAS: proc sort data=mdm_int.gis_gp_adresse(drop=s_gp_herkunft rename=(gp_nummer=partner_id)) out=gis_gp_adresse; by i_gis_adresse; run;
gis_gp_adresse = (
    mdm_int
    .query("s_gp_herkunft.isna()")
    .rename(columns={"gp_nummer": "partner_id"})
    .drop(columns="s_gp_herkunft")
    .sort_values(by="i_gis_adresse")
).reset_index(drop=True)

# SAS: proc sort data=mdm_int.gis_adresse_geo(keep=i_gis_adresse kgs22_acxiom) out=gis_adresse_geo; by i_gis_adresse; run;
gis_adresse_geo = (
    mdm_int
    .query("kgs22_acxiom != ''")
    .sort_values(by="i_gis_adresse")
).reset_index(drop=True)

# SAS: data partner_kgs22;
# merge gis_gp_adresse gis_adresse_geo;
# by i_gis_adresse;
# if kgs22_acxiom ne "" and partner_id ne .;
# run;
partner_kgs22 = pd.merge(
    gis_gp_adresse,
    gis_adresse_geo,
    on="i_gis_adresse",
    how="inner"
).query("kgs22_acxiom != '' and partner_id != .")

# SAS: data partner_kgs22_2;
# set partner_kgs22
#     mdm_int.x_temp_partner_wm_kgs22(keep=kgs22_acxiom partner_id where=(kgs22_acxiom ne "" and partner_id ne .));
# run;
partner_kgs22_2 = pd.merge(
    partner_kgs22,
    mdm_int
    .query("x_temp_partner_wm_kgs22[kgs22_acxiom != '', partner_id != .]")
    [["kgs22_acxiom", "partner_id"]]
    .rename(columns={"kgs22_acxiom": "kgs22_acxiom_new", "partner_id": "partner_id_new"}),
    on=["kgs22_acxiom", "partner_id"],
    how="left"
).fillna({"kgs22_acxiom_new": "", "partner_id_new": "."})

# SAS: proc sort data=partner_kgs22_2 out=partner_kgs22_3 nodupkey; by partner_id; run;
partner_kgs22_3 = partner_kgs22_2.drop_duplicates(subset="partner_id").reset_index(drop=True)
# Placeholder for actual dataset loading and aggregation logic
mdm_int = pd.DataFrame()  # Replace with actual dataset loading

# SAS: drop=s_gp_herkunft rename=(gp_nummer=partner_id)
gis_gp_adresse = (
    mdm_int
    .query("s_gp_herkunft.isna()")
    .rename(columns={"gp_nummer": "partner_id"})
    .drop(columns="s_gp_herkunft")
    .sort_values(by="i_gis_adresse")
).reset_index(drop=True)

# SAS: keep=i_gis_adresse kgs22_acxiom
gis_adresse_geo = (
    mdm_int
    .query("kgs22_acxiom != ''")
    .sort_values(by="i_gis_adresse")
).reset_index(drop=True)

# SAS: merge gis_gp_adresse gis_adresse_geo
# SAS: by i_gis_adresse
# SAS: if kgs22_acxiom ne "" and partner_id ne .
partner_kgs22 = pd.merge(
    gis_gp_adresse,
    gis_adresse_geo,
    on="i_gis_adresse",
    how="inner"
).query("kgs22_acxiom != '' and partner_id != .")

# SAS: merge with x_temp_partner_wm_kgs22
partner_kgs22_2 = pd.merge(
    partner_kgs22,
    mdm_int
    .query("x_temp_partner_wm_kgs22[kgs22_acxiom != '', partner_id != .]")
    [["kgs22_acxiom", "partner_id"]],
    on=["kgs22_acxiom", "partner_id"],
    how="left"
).fillna({"kgs22_acxiom_new": "", "partner_id_new": "."})

# SAS: drop duplicates
partner_kgs22_3 = partner_kgs22_2.drop_duplicates(subset="partner_id").reset_index(drop=True)