# ---------------------------------------------------------------
# Macro: create_all_wg() - generate all WG tables
#         (full range + specific range per iteration)
# ---------------------------------------------------------------

# Assume these are defined/loaded:
# akt_review: str   = current review cycle (e.g. '202401')
# anzahl_wg: int    = total number of WG iterations (e.g. 12)
# all_wg_df: pd.DataFrame = loaded dataset ('all_wg')
# all_wg_range_df: pd.DataFrame = loaded dataset ('all_wg_range')

# Function: create_table(name: str, df: pd.DataFrame, suffix: str = '') -> None
"""Create WG table based on index matching"""
def create_table(name: str, df: pd.DataFrame, suffix: str = '') -> None:
    """Create WG table based on index matching"""
    global akt_review  # Access outer scope variable
    wg_i = f"{name}"  # Simple string formatting
    
    # Full range creation
    wg_full_df = df[df.index.str.contains(wg_i)].copy()
    wg_full_df.to_csv(f"wm{akt_review}.womo_{akt_review}_wg_{wg_i}.csv", index=False)
    print(f"Creating WG {wg_i}: wg_{wg_i}")
    
    # Specific range creation (if applicable)
    wg_range_df = all_wg_range_df[all_wg_range_df.index.str.contains(wg_i)]
    if not wg_range_df.empty:
        wg_range_df.to_csv(f"wm{akt_review}.womo_{akt_review}_wg_{wg_i}_range.csv", index=False)
        print(f"Creating WG {wg_i} (range): wg_{wg_i}_range")

# Main macro execution
anzahl_wg = 12  # Total number of WG iterations
for i in range(1, anzahl_wg + 1):
    wg_i = f"{i}"
    create_table(wg_i, all_wg_df)
    create_table(w