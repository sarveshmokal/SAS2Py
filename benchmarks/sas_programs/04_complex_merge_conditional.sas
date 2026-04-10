/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Complex
   Concepts: MERGE, BY, WHERE, RENAME, KEEP, IN= flags, conditional assignment
*/

data kunden_01;
merge ar.v_ar_ar_filialkunde_hist(where=(monat_id=202504)
                                          rename=(bestandsfilialnummer=fil kundenstammnummer=kdnr)
                                  keep=bestandsfilialnummer kundenstammnummer partner_id A_S_GBM monat_id A_E_GEOSTATUS
                                 )
            kupo.Kfrm_basis_d9_202504(keep=fil kdnr PARTNER_ID_MASTER gb_sub)
;
by fil kdnr;

if gb_sub in ("P1","P2") then target= gb_sub;
else if A_S_GBM in ("50","51","52","55","56") then target = "WM";

if target ne "" and partner_id ne .;
run;
