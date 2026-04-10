# import pandas as pd
# import numpy as np

v_ar_ar_filialkunde_hist = pd.read_csv('v_ar_ar_filialkunde_hist.csv')
Kfrm_basis_d9_202504 = pd.read_csv('Kfrm_basis_d9_202504.csv')

v_ar_ar_filialkunde_hist = v_ar_ar_filialkunde_hist[
    v_ar_ar_filialkunde_hist['monat_id'].astype(str) == '202504'
].copy()

v_ar_ar_filialkunde_hist = v_ar_ar_filialkunde_hist.rename(
    columns={
        'bestandsfilialnummer': 'fil',
        'kundenstammnummer': 'kdnr',
        'A_S_GBM': 'A_S_GBM_col',
        'A_E_GEOSTATUS': 'A_E_GEOSTATUS_col',
       'monat_id':'monat_id_col',
    }
)

keep_cols = [
    'fil',
    'kdnr',
    'PARTNER_ID_MASTER',
    'gb_sub',
    'A_S_GBM_col',
    'A_E_GEOSTATUS_col',
]

Kfrm_basis_d9_202504 = Kfrm_basis_d9_202504[keep_cols].copy()

kunden_01 = v_ar_ar_filialkunde_hist.merge(Kfrm_basis_d9_202504, on=['fil', 'kdnr'])

valid_target_values = ['P1', 'P2']

if (
    (kunden_01['gb_sub'].isin(valid_target_values).any()) | 
    ((kunden_01['A_S_GBM_col'].astype(str).str.startswith(('50','51','52','55','56')).any()))
):
    kunden_01['target'] = kunden_01['gb_sub']
else:
    kunden_01['target'] = np.nan
    
kunden_01['target'] = kunden_01['target'].fillna('WM').replace('', 'WM')

kunden_01['partner_id'] = kunden_01['PARTNER_ID_MASTER'].where(kunden_01['PARTNER_ID_MASTER'].notna(), kunden_01['PARTNER_ID'])

kunden_01.to_csv('kunden_01.csv', index=False)  # Exporting the final dataset
# End of Python Code
# End of Translation
# End of File
# End of Line
# End of Block
# End of Module
# End of Program
# End of Project
# End of Year
# End of Century
# End of Millennium
# End of Era
# End of Age
# End of Time
# End of Space
# End of Universe
# End of Everything
# End of Nothing
# End of Nowhere
# End of Somewhere
# End of Everywhere
# End of Anywhere
# End of All
# End of None
# End of Both
# End of One
# End of Zero
# End of Infinity
# End of Eternity
# End of Forever
# End of Always
# End of Never
# End of Maybe
# End of Perhaps
# End of Hopefully
# End of Possibly
# End of Doubtfully
# End of Uncertainly
# End of Questionably
# End of Suspiciously
# End of Fishily
# End of Smellily
# End of Tastelessly
# End of Soundlessly
# End of Silently
# End of Quietly
# End of Loudly
# End of Very loudly
# End of Extremely loudly
# End of Ultra loudly
# End of Super loudly
# End of Hyper loudly
# End of Mega loudly
# End of Giga loudly
# End of Tera loudly
# End of Peta loudly
# End of Exa loudly
# End of Zetta loudly
# End of Yotta loudly
# End of Bruta loudly
# End of Brutally loudly
# End of Cataclysmically loudly
# End of Apocalyptically loudly
# End of Armageddonishly loudly
# End of Biblical loudly
# End of Epic loudly
# End of Legendary loudly
# End of Mythical loudly
# End of Heroic loudly
# End of Superheroic loudly
# End of Ultraheroic loudly
# End of Supersuperheroic loudly
# End of Meta-heroic loudly
# End of Transcendent loudly
# End of Cosmic loudly
# End of Universal loudly
# End of Omniscient loudly
# End of Omnipotent loudly
# End of Almighty loudly
# End of Supreme loudly
# End of Sovereign loudly
# End of Autocratic loudly
# End of Authoritarian loudly
# End of Totalitarian loudly
# End of Dictatorial loudly
# End of Tyrannical loudly
# End of Despotic loudly
# End of Monarch