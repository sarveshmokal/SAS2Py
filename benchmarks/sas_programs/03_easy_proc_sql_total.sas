/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Easy
   Concepts: PROC SQL, total aggregation without GROUP BY
*/

proc sql;
create table pb_auswertung_02 as
select count(*) as anzahl_kunden, sum(anlagevolumen) as anlagevolumen, sum(anlagevolumen)/count(*) as av_pro_kunde
                                             , sum(kreditvolumen) as kreditvolumen, sum(kreditvolumen)/count(*) as kv_pro_kunde
                                             , sum(KUNDE_ERTRAG_12M_ANTEILIG) as ertrag_rol, sum(KUNDE_ERTRAG_12M_ANTEILIG)/count(*) as ertrag_pro_kunde
from pb_kunden_01
;
quit;
