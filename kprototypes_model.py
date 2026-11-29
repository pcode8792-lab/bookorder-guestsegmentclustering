import numpy as np
from kmodes.kprototypes import KPrototypes

def build_model(n_clusters=4,gamma=None,random_state=42):
    return KPrototypes(n_clusters=n_clusters,init='Cao',n_init=5,verbose=0,gamma=gamma,random_state=random_state)

def make_mixed_array(df,features,numerical,categorical):
    X=df[features].copy()
    for c in numerical: X[c]=X[c].fillna(X[c].median()).astype(float)
    for c in categorical: X[c]=X[c].fillna('Unknown').astype(str)
    return X.to_numpy(), [features.index(c) for c in categorical]
