kunden_02 = (
    df_kunden_01
    .groupby('partner_id', as_index=False)
    .agg({'target': 'max', 'A_E_GEOSTATUS': 'max'})
    .sort_values(by='partner_id')
)

# Save the result
kunden_02.to_csv('kunden_02.csv', index=False)  # Note: Index=False for CSV output