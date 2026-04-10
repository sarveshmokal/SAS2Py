import pandas as pd

mask_xy_v = ((kunden_01['target'] == 'X') | (kunden_01['target'] == 'Y')) & (kunden_01['A_E_GEOSTATUS'] == 'V')

kunden_06 = (
    kunden_01[mask_xy_v]
   .groupby('partner_id', as_index=False)
   .agg({
        'target':'max',
        'A_E_GEOSTATUS':'max'
    })
)

kunden_06 = kunden_06.sort_values(by='partner_id')  # Equivalent to order by partner_id in SAS

# Note: The