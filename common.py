import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def prepare_matrix(df, features):
    X=df[features].copy()
    categorical=X.select_dtypes(include=['object','category','bool']).columns.tolist()
    numerical=[c for c in X.columns if c not in categorical]
    num_pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    cat_pipe=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=True))])
    transformer=ColumnTransformer([('num',num_pipe,numerical),('cat',cat_pipe,categorical)],remainder='drop')
    matrix=transformer.fit_transform(X)
    return matrix, transformer, numerical, categorical
