def rank_models(results):
    """Rank by silhouette high and DBI low; missing metrics rank last."""
    import pandas as pd
    df=pd.DataFrame(results)
    if df.empty:return df
    df['sil_rank']=df['silhouette'].rank(ascending=False,na_option='bottom')
    df['db_rank']=df['davies_bouldin'].rank(ascending=True,na_option='bottom')
    df['combined_rank']=df['sil_rank']+df['db_rank']
    return df.sort_values('combined_rank')
