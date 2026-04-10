/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Advanced
   Concepts: %MACRO as SQL fragment, boolean sum expressions, CALCULATED keyword, service provider breakdown
*/

%macro aggregation;
       , sum(1) as anzahl_trans
       , sum(gebuehren > 0) as anzahl_trans_geb
       , sum(gebuehren) as gebuehren
       , sum(dienstleister = "Capita") as anzahl_trans_cap
       , sum((gebuehren > 0)*(dienstleister = "Capita")) as anzahl_trans_geb_cap
       , sum(gebuehren*(dienstleister = "Capita")) as gebuehren_cap
       , sum(dienstleister = "Concentrix") as anzahl_trans_con
       , sum((gebuehren > 0)*(dienstleister = "Concentrix")) as anzahl_trans_geb_con
       , sum(gebuehren*(dienstleister = "Concentrix")) as gebuehren_con
       , sum(dienstleister = "Foundever") as anzahl_trans_found
       , sum((gebuehren > 0)*(dienstleister = "Foundever")) as anzahl_trans_geb_found
       , sum(gebuehren*(dienstleister = "Foundever")) as gebuehren_found
       , sum(dienstleister = "TAS") as anzahl_trans_tas
       , sum((gebuehren > 0)*(dienstleister = "TAS")) as anzahl_trans_geb_tas
       , sum(gebuehren*(dienstleister = "TAS")) as gebuehren_tas
       , sum(dienstleister = "Teleperformance") as anzahl_trans_telper
       , sum((gebuehren > 0)*(dienstleister = "Teleperformance")) as anzahl_trans_geb_telper
       , sum(gebuehren*(dienstleister = "Teleperformance")) as gebuehren_telper
       , sum(dienstleister = "Telus") as anzahl_trans_telus
       , sum((gebuehren > 0)*(dienstleister = "Telus")) as anzahl_trans_geb_telus
       , sum(gebuehren*(dienstleister = "Telus")) as gebuehren_telus
       , sum(dienstleister = "Intern / Unbekannt") as anzahl_trans_int
       , sum((gebuehren > 0)*(dienstleister = "Intern / Unbekannt")) as anzahl_trans_geb_int
       , sum(gebuehren*(dienstleister = "Intern / Unbekannt")) as gebuehren_int
       , calculated gebuehren / calculated anzahl_trans as geb_je_trans
%mend;

proc sql;
create table auswertung_kontomodell as
select kontomodell
       %aggregation
from ueberweisungen_04
group by kontomodell
order by kontomodell
;
quit;

proc sql;
create table auswertung_segment as
select segment
       %aggregation
from ueberweisungen_04
group by segment
order by segment
;
quit;
