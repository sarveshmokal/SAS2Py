import pandas as pd

pb_kunden_01 = pd.read_csv("pb_kunden_01.csv")

result = {
    "anzahl_kunden": len(pb_kunden_01),
    "anlagevolumen": pb_kunden_01["Anlagevolumen"].sum(),
    "av_pro_kunde": pb_kunden_01["Anlagevolumen"].mean(),
    "kreditvolumen": pb_kunden_01["Kreditvolumen"].sum(),
    "kv_pro_kunde": pb_kunden_01["Kreditvolumen"].mean(),
    "ertrag_rol": pb_kunden_01["KUNDE_ERTRAG_12M_ANTEILIG"].sum(),
    "ertrag_pro_kunde": pb_kunden_01["KUNDE_ERTRAG_12M_ANTEILIG"].mean()
}

print(result)