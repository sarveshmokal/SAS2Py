/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Complex
   Concepts: PROC SORT with DROP/RENAME, sequential MERGE, filtering on non-missing
*/

proc sort data=mdm_int.gis_gp_adresse(drop=s_gp_herkunft rename=(gp_nummer=partner_id)) out=gis_gp_adresse; by i_gis_adresse; run;

proc sort data=mdm_int.gis_adresse_geo(keep=i_gis_adresse kgs22_acxiom) out=gis_adresse_geo; by i_gis_adresse; run;

data partner_kgs22;
merge gis_gp_adresse gis_adresse_geo;
by i_gis_adresse;
if kgs22_acxiom ne "" and partner_id ne .;
run;

data partner_kgs22_2;
set partner_kgs22
    mdm_int.x_temp_partner_wm_kgs22(keep=kgs22_acxiom partner_id where=(kgs22_acxiom ne "" and partner_id ne .))
;
run;

proc sort data=partner_kgs22_2 out=partner_kgs22_3 nodupkey; by partner_id; run;
