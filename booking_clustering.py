from models.common import prepare_matrix
from models.kmeans_model import build_model as kmeans
from models.gmm_model import build_model as gmm
from models.agglomerative_model import build_model as agg
from models.kprototypes_model import build_model as kp, make_mixed_array
from evaluation.clustering_metrics import evaluate_clustering
from evaluation.model_comparison import rank_models
import numpy as np

def run_booking_models(df,features,n_clusters=4,algorithms=None,params=None,max_fit_rows=10000):
    return run_segmentation(df,features,n_clusters,algorithms,params,max_fit_rows)

def run_segmentation(df,features,n_clusters=4,algorithms=None,params=None,max_fit_rows=10000):
    algorithms=algorithms or ['K-Means','GMM','Agglomerative','K-Prototypes']; params=params or {}
    work=df[features].copy().reset_index(drop=True)
    # Fit on a reproducible sample to keep hierarchical clustering practical.
    rng=np.random.default_rng(42); fit_idx=np.arange(len(work)) if len(work)<=max_fit_rows else np.sort(rng.choice(len(work),max_fit_rows,replace=False))
    fit_df=work.iloc[fit_idx]
    matrix,transformer,numerical,categorical=prepare_matrix(fit_df,features)
    results=[]; outputs={}
    for name in algorithms:
        p=params.get(name,{})
        try:
            if name=='K-Means':
                model=kmeans(n_clusters,p.get('init','k-means++'),p.get('n_init',20)); labels_fit=model.fit_predict(matrix); labels=model.predict(transformer.transform(work))
            elif name=='GMM':
                dense=matrix.toarray() if hasattr(matrix,'toarray') else matrix
                model=gmm(n_clusters,p.get('covariance_type','diag')); model.fit(dense); labels_fit=model.predict(dense)
                full=transformer.transform(work); labels=model.predict(full.toarray() if hasattr(full,'toarray') else full)
            elif name=='Agglomerative':
                model=agg(n_clusters,p.get('linkage','ward')); labels_fit=model.fit_predict(matrix)
                # Approximate out-of-sample assignment by nearest fitted cluster centroid.
                dense=matrix.toarray() if hasattr(matrix,'toarray') else matrix
                centroids=np.vstack([dense[labels_fit==c].mean(axis=0) for c in range(n_clusters)])
                allx=transformer.transform(work); allx=allx.toarray() if hasattr(allx,'toarray') else allx
                labels=((allx[:,None,:]-centroids[None,:,:])**2).sum(axis=2).argmin(axis=1)
            elif name=='K-Prototypes':
                raw,cat_idx=make_mixed_array(fit_df,features,numerical,categorical)
                model=kp(n_clusters,p.get('gamma')); labels_fit=model.fit_predict(raw,categorical=cat_idx)
                fullraw,_=make_mixed_array(work,features,numerical,categorical); labels=model.predict(fullraw,categorical=cat_idx)
            else: continue
            metrics=evaluate_clustering(matrix,labels_fit)
            outputs[name]={'labels':labels,'model':model,'metrics':metrics,'fit_indices':fit_idx}
            results.append({'model':name,**metrics,'fit_rows':len(fit_idx)})
        except Exception as e:
            results.append({'model':name,'silhouette':np.nan,'davies_bouldin':np.nan,'calinski_harabasz':np.nan,'fit_rows':len(fit_idx),'error':str(e)})
    return outputs,rank_models(results)
