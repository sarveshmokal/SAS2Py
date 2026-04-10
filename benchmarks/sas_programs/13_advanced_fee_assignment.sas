/* Source: Deutsche Bank SAS Analyst (René Michel)
   Difficulty: Advanced
   Concepts: MERGE multiple datasets, FORMAT statement, conditional fee assignment, complex business logic
*/

data ueberweisungen_04;
merge ueberweisungen_03(in=a)
      konto_daten_3
      konzern_konto_daten_2
;
by bestandsfilialnummer kundenstammnummer;
if a;

format kontomodell $200.;
if kontomodell_gelb ne '' then kontomodell = kontomodell_gelb;
else if kontomodell_blau ne '' then kontomodell = kontomodell_blau;
else kontomodell = "0: unbekannt";

if kontomodell = "0: Gelbes Kontomodell nicht zuordenbar" then gebuehren = 0;
else if kontomodell = "0: unbekannt" then gebuehren = 0;
else if kontomodell = "1: Anderkonto" then gebuehren = 0;
else if kontomodell = "1: BB Treuhandkonten" then gebuehren = 0;
else if kontomodell = "2: Business KomfortKonto" then gebuehren = 2.5;
else if kontomodell = "1: Guthabenkonto" then gebuehren = 0;
else if kontomodell = "1: Mietkaution" then gebuehren = 0;
else if kontomodell = "2: Pfaendungsschutzkonto" then gebuehren = 1.5;
else if kontomodell = "1: Sonstige ZV-Konten" then gebuehren = 0;
else if kontomodell = "2: ZV-Konto mit Einzelabrechnung" then gebuehren = 0.75;
else if kontomodell = "3: ZV-Konto mit Sonderkonditionen" then gebuehren = 0;
else if kontomodell = "2: AktivKonto" then gebuehren = 1.5;
else if kontomodell = "2: Business AktivKonto" then gebuehren = 2.5;
else if kontomodell = "2: Business PlusKonto" then gebuehren = 2.5;
else if kontomodell = "2: Das Junge Konto" then gebuehren = 1.5;
else if kontomodell = "2: Giro direkt" then gebuehren = 2.5;
else if kontomodell = "2: PlusKonto" then gebuehren = 0.75;
else if kontomodell = "3: BestKonto" then gebuehren = 0;
else if kontomodell = "3: Giro plus" then gebuehren = 1.9;
else if kontomodell = "4: Giro basis" then gebuehren = 1.9;
else if kontomodell = "5: Giro extra plus" then gebuehren = 0;
else if kontomodell = "6: Giro start direkt" then gebuehren = 0;
else if kontomodell = "1: Giro pur" then gebuehren = 6;
run;
