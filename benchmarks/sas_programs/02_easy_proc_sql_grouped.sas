/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Easy
   Concepts: PROC SQL, GROUP BY, aggregation functions, computed columns
*/

proc sql;
create table pb_auswertung_01 as
select KUNDE_ALTER, count(*) as anzahl_kunden, sum(anlagevolumen) as anlagevolumen, sum(anlagevolumen)/count(*) as av_pro_kunde
                                             , sum(kreditvolumen) as kreditvolumen, sum(kreditvolumen)/count(*) as kv_pro_kunde
                                             , sum(KUNDE_ERTRAG_12M_ANTEILIG) as KUNDE_ERTRAG_12M_ANTEILIG, sum(KUNDE_ERTRAG_12M_ANTEILIG)/count(*) as ertrag_pro_kunde
from pb_kunden_01
group by KUNDE_ALTER
order by KUNDE_ALTER
;
quit;
