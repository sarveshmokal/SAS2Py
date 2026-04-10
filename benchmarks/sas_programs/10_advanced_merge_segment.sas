/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Advanced
   Concepts: MERGE with RENAME, INPUT function (type conversion), multi-dataset merge, segment classification
*/

data ueberweisungen_02;
merge ueberweisungen_01(in=a)
      Employees_01(rename=(dblegi=agentid))
;
by agentid;
if a;
if dienstleister = "" then dienstleister = "Intern / Unbekannt";
bestandsfilialnummer = input(branch,3.);
kundenstammnummer = input(account,7.);
run;

proc sort data=ueberweisungen_02; by bestandsfilialnummer kundenstammnummer; run;

data ueberweisungen_03;
merge ueberweisungen_02(in=a)
      kunde_daten
      kfrm_basis(rename=(fil=bestandsfilialnummer kdnr=kundenstammnummer))
;
by bestandsfilialnummer kundenstammnummer;
if a;
if betr_marke = "G" then segment = "Postbank";
else if gb_sub = "P1" then segment = "Deutsche Bank Personal Banking";
else if gb_sub = "P2" then segment = "Deutsche Bank Private Banking";
else if gb_sub in ("F1","F2","F3") then segment = "Deutsche Bank Firmenkunden";
else segment = "unbekannt";
run;
