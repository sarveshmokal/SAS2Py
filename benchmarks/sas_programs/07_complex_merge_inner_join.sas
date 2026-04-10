/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Complex
   Concepts: MERGE with IN= flags (inner join), PROC SORT, sequential data pipeline
*/

proc sort data=kunden_03; by kgs22_acxiom; run;

proc sort data=mdm_int.x_temp_acxiom_testdaten out=x_temp_acxiom_testdaten; by kgs22241; run;

data kunden_04;
merge kunden_03(in=a)
      x_temp_acxiom_testdaten(in=b rename=(kgs22241=kgs22_acxiom))
;
by kgs22_acxiom;
if a and b;
run;
