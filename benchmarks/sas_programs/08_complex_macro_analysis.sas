/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Complex
   Concepts: %MACRO/%MEND, parameterized PROC SQL, boolean sum expressions, macro invocation
*/

%macro auswertung(var);
proc sql;
create table ausw_&var. as
select &var., count(*) as anzahl_partner,
                        sum(target = "P1") as anzahl_peb,
                        sum(target = "P2") as anzahl_pb,
                        sum(target = "WM") as anzahl_wm,
                        sum(target = "P1") / count(*) as anteil_peb,
                        sum(target = "P2") / count(*) as anteil_pb,
                        sum(target = "WM") / count(*) as anteil_wm,
                        sum(A_E_GEOSTATUS = "1") / count(*) as anteil_geo1,
                        sum(A_E_GEOSTATUS = "2") / count(*) as anteil_geo2,
                        sum(A_E_GEOSTATUS = "3") / count(*) as anteil_geo3,
                        sum(A_E_GEOSTATUS = "4") / count(*) as anteil_geo4,
                        sum(A_E_GEOSTATUS = "5") / count(*) as anteil_geo5,
                        sum(A_E_GEOSTATUS = "6") / count(*) as anteil_geo6,
                        sum(A_E_GEOSTATUS = "7") / count(*) as anteil_geo7,
                        sum(A_E_GEOSTATUS = "8") / count(*) as anteil_geo8,
                        sum(A_E_GEOSTATUS = "9") / count(*) as anteil_geo9
from kunden_04
group by &var.
order by &var.
;
quit;
%mend;

%auswertung(PREMIUM_MERKMAL);
%auswertung(GEB_LAGE);
%auswertung(REGIO);
