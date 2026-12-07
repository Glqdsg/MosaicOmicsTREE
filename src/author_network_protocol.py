"""Read author network recipes without importing author run.py or test data."""
import ast
import hashlib
from pathlib import Path
import numpy as np

SCREEN_NETWORKS=('PCNET','MULTINET','STRINGdb')
SCREEN_FOLDS=tuple(range(5))

def build_development_folds(h5_path):
    """Exact author train|val OR and SKFold; explicit four-key whitelist."""
    import h5py
    from sklearn.model_selection import StratifiedKFold
    with h5py.File(h5_path,'r') as f:
        yt=f['y_train'][:].reshape(-1);yv=f['y_val'][:].reshape(-1)
        mt=f['mask_train'][:].reshape(-1);mv=f['mask_val'][:].reshape(-1)
    if not (yt.shape==yv.shape==mt.shape==mv.shape):raise ValueError('Development shapes')
    if not all(np.isin(a,[0,1]).all() for a in (yt,yv,mt,mv)):raise ValueError('Development binary values')
    y=np.logical_or(yt,yv);ids=np.flatnonzero(np.logical_or(mt,mv))
    result={}
    for fold,(t,v) in enumerate(StratifiedKFold(n_splits=10,shuffle=True,random_state=100).split(ids,y[ids])):
        result[f'train_id_{fold}']=ids[t];result[f'train_label_{fold}']=y[ids[t]]
        result[f'val_id_{fold}']=ids[v];result[f'val_label_{fold}']=y[ids[v]]
    return result

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def author_configs(source):
    """Extract literal process_data calls; never execute its H5 reader."""
    result={}
    positional=('dataset','channels','neighbors','layers','lr','method','folds')
    for node in ast.walk(ast.parse(Path(source).read_text())):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.func.id!='process_data':continue
        values=[ast.literal_eval(v) for v in node.args]
        row=dict(zip(positional,values))
        row.update({k.arg:ast.literal_eval(k.value) for k in node.keywords})
        if row['dataset'] in result:raise ValueError('Duplicate network recipe')
        result[row['dataset']]=row
    return result

def load_inner(path,fold,expected_sha):
    """Only declared development fields; no H5 or test array access."""
    if fold not in range(10) or sha(path)!=expected_sha:raise ValueError('Fold manifest identity')
    with np.load(path,allow_pickle=False) as z:
        ti=z[f'train_id_{fold}'].copy();ty=z[f'train_label_{fold}'].copy().reshape(-1)
        vi=z[f'val_id_{fold}'].copy();vy=z[f'val_label_{fold}'].copy().reshape(-1)
    for ids,y in ((ti,ty),(vi,vy)):
        if ids.ndim!=1 or len(ids)!=len(y) or len(np.unique(ids))!=len(ids):raise ValueError('Role axis/duplicates')
        if not np.issubdtype(ids.dtype,np.integer) or not np.isin(y,[0,1]).all():raise ValueError('Role values')
    if np.intersect1d(ti,vi).size:raise ValueError('Train validation overlap')
    return dict(train_ids=ti,train_labels=ty,val_ids=vi,val_labels=vy)
