/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Complex
   Concepts: PROC SQL, MAX aggregation, GROUP BY, deduplication via aggregation
*/

proc sql;
create table kunden_02 as
select partner_id, max(target) as target, max(A_E_GEOSTATUS) as A_E_GEOSTATUS
from kunden_01
group by partner_id
order by partner_id
;
quit;
