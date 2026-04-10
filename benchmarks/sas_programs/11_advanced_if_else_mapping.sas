/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Advanced
   Concepts: Long IF-ELSE chain, product ID to account model mapping, German banking terminology
*/

data konto_daten_2;
set konto_daten;

     if crm_pid = 1100001 then kontomodell_blau = "2: PlusKonto";
else if crm_pid = 1100002 then kontomodell_blau = "2: PlusKonto";
else if crm_pid = 1200001 then kontomodell_blau = "2: AktivKonto";
else if crm_pid = 1200002 then kontomodell_blau = "2: AktivKonto";
else if crm_pid = 1300001 then kontomodell_blau = "2: Das Junge Konto";
else if crm_pid = 1300002 then kontomodell_blau = "2: Das Junge Konto";
else if crm_pid = 1400001 then kontomodell_blau = "2: ZV-Konto mit Einzelabrechnung";
else if crm_pid = 1400002 then kontomodell_blau = "2: ZV-Konto mit Einzelabrechnung";
else if crm_pid = 1500001 then kontomodell_blau = "3: ZV-Konto mit Sonderkonditionen";
else if crm_pid = 1500002 then kontomodell_blau = "3: ZV-Konto mit Sonderkonditionen";
else if crm_pid = 1600001 then kontomodell_blau = "2: Business PlusKonto";
else if crm_pid = 1600002 then kontomodell_blau = "2: Business PlusKonto";
else if crm_pid = 1700001 then kontomodell_blau = "2: Business AktivKonto";
else if crm_pid = 1700002 then kontomodell_blau = "2: Business AktivKonto";
else if crm_pid = 1750001 then kontomodell_blau = "2: Business KomfortKonto";
else if crm_pid = 1750002 then kontomodell_blau = "2: Business KomfortKonto";
else if crm_pid = 1800001 then kontomodell_blau = "3: BestKonto";
else if crm_pid = 1800002 then kontomodell_blau = "3: BestKonto";
else if crm_pid = 1850001 then kontomodell_blau = "3: Business BestKonto";
else if crm_pid = 1850002 then kontomodell_blau = "3: Business BestKonto";
else if crm_pid = 1861001 then kontomodell_blau = "1: BB MAGIC Basic";
else if crm_pid = 1861002 then kontomodell_blau = "1: BB MAGIC Basic";
else if crm_pid = 1862001 then kontomodell_blau = "1: BB MAGIC Classic";
else if crm_pid = 1862002 then kontomodell_blau = "1: BB MAGIC Classic";
else if crm_pid = 1863001 then kontomodell_blau = "1: BB MAGIC Gold";
else if crm_pid = 1863002 then kontomodell_blau = "1: BB MAGIC Gold";
else if crm_pid = 1864001 then kontomodell_blau = "1: BB Magic Young, mit Dispo";
else if crm_pid = 1864002 then kontomodell_blau = "1: BB Magic Young, ohne Dispo";
else if crm_pid = 1865000 then kontomodell_blau = "1: BB Geschaeftsgirokonto Standard";
else if crm_pid = 1866000 then kontomodell_blau = "1: BB Geschaeftskonto";
else if crm_pid = 1867000 then kontomodell_blau = "1: BB Flexkonto (Standard)";
else if crm_pid = 1868000 then kontomodell_blau = "1: BB Flexkonto (Sonder)";
else if crm_pid = 1869000 then kontomodell_blau = "1: BB Treuhandkonten";
else if crm_pid = 1891000 then kontomodell_blau = "2: Pfaendungsschutzkonto";
else if crm_pid = 1892000 then kontomodell_blau = "1: Mietkaution";
else if crm_pid = 1893000 then kontomodell_blau = "1: Guthabenkonto";
else if crm_pid = 1894000 then kontomodell_blau = "1: Anderkonto";
else if crm_pid = 1897000 then kontomodell_blau = "1: Sonstige ZV-Konten";
else if crm_pid = 1899000 then kontomodell_blau = "1: Sonstige Konten";
else kontomodell_blau = "0: unbekannt";

run;
