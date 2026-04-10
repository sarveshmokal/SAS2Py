/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Advanced
   Concepts: PROC SQL, CASE WHEN, subquery, MAX aggregation, SAS date literals, product mapping
*/

proc sort data=mdm_int.konzern_person_hat_konto_h(keep=bestandsfilialnummer kundenstammnummer unterkonto s_sparte s_produkt gueltig_seit gueltig_bis where=(s_sparte = "giro" and gueltig_seit <= "30APR2025"d and gueltig_bis >= "30APR2025"d and bestandsfilialnummer ne .))
          out=konzern_konto_daten; by bestandsfilialnummer kundenstammnummer; run;

proc sort data=konzern_konto_daten nodupkey; by bestandsfilialnummer kundenstammnummer unterkonto s_produkt; run;

proc sql;
create table konzern_konto_daten_2 as
select bestandsfilialnummer, kundenstammnummer, max(kontomodell_gelb) as kontomodell_gelb
from (
select bestandsfilialnummer, kundenstammnummer, unterkonto,
       case when s_produkt = "GIRO ONL" then "2: Giro direkt"
            when s_produkt in ("DKW PLUS","GIRO PLUS") then "3: Giro plus"
            when s_produkt in ("JEDERMANN") then "4: Giro basis"
            when s_produkt in ("DKW EXTRA","GIRO EXTRA") then "5: Giro extra plus"
            when s_produkt in ("GIRO START") then "6: Giro start direkt"
            when s_produkt in ("GIRO PUR") then "1: Giro pur"
            else "0: Gelbes Kontomodell nicht zuordenbar" end as kontomodell_gelb
from konzern_konto_daten)
group by bestandsfilialnummer, kundenstammnummer
order by bestandsfilialnummer, kundenstammnummer
;
quit;
