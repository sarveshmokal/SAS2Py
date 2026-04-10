/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Advanced
   Concepts: SET with multiple datasets, IN= flags for source identification, UPCASE function, conditional assignment chain
*/

data employees_01;
set employees_capita(in=a where=(dblegi ne '') keep=dblegi)
    employees_capita2(in=a2 where=(dblegi ne '') keep=dblegi)
    employees_concentrix(in=b where=(dblegi ne '') keep=dblegi)
    employees_teleperformance(in=c where=(dblegi ne '') keep=dblegi)
    employees_foundever(in=d where=(dblegi ne '') keep=dblegi)
    employees_tas(in=e where=(dblegi ne '') keep=dblegi)
    employees_tas2(in=e2 where=(dblegi ne '') keep=dblegi)
    employees_telus(in=f where=(dblegi ne '') keep=dblegi)
    employees_telus2(in=f2 where=(dblegi ne '') keep=dblegi)
;
if a or a2 then dienstleister = "Capita";
else if b then dienstleister = "Concentrix";
else if c then dienstleister = "Teleperformance";
else if d then dienstleister = "Foundever";
else if e or e2 then dienstleister = "TAS";
else if f or f2 then dienstleister = "Telus";
else dienstleister = "unknown";

dblegi=upcase(dblegi);
run;

proc sort data=employees_01 nodupkey; by dblegi; run;
