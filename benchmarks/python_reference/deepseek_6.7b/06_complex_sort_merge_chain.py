import pandas as pd

def merge_with_acxiom_testdata(df_kunden: pd.DataFrame) -> pd.DataFrame:
    """
    Merge with Acxiom test data
    
    Args:
        df_kunden: Kundendaten mit KGS22_ACXIOM
        
    Returns:
        Merged DataFrame
    """
    # Sorting is required for merging
    df_kunden = df_kunden.sort_values('kgs22_acxiom')
    df_acxiom = pd.read_csv('/path/to/x_temp_acxiom_testdaten.csv').rename(columns={'kgs22241': 'kgs22_acxiom'})
    df_acxiom = df_acxiom.sort_values('kgs22_acxiom')
    
    # Merge on kgs22_acxiom column
    merged_df = pd.merge(df_kunden, df_acxiom, how='inner', left_on='kgs22_acxiom', right_on='kgs22_acxiom')
    
    return merged_df