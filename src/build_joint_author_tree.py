"""Network-specific fresh author TREE configuration; caller supplies runtime."""
from pathlib import Path
import numpy as np
from joint_author_tree_heads import attach_joint,restore_fresh_snapshot

def build(config_class,tree_class,recipe,inputs,unit,k,tf,arm,pm16,snapshot=None,permutation=None,fold=0):
    required={'features','degree','neighbors','spatial'}
    if set(inputs)!=required:raise ValueError('Explicit graph inputs only')
    if fold not in range(10):raise ValueError('Original inner fold')
    c=config_class();c.dataset=recipe['dataset'];c.K_Fold=fold
    c.d_model=64;c.n_layers=recipe['layers'];c.concat_n_layers=c.n_layers
    c.l2_weight=5e-7;c.lr=recipe['lr'];c.batch_size=recipe['bz'];c.n_epoch=100;c.num_heads=4
    c.n_graphs=recipe['channels'];c.n_neighbors=recipe['neighbors'];c.dropout=recipe['dropout']
    c.training=True;c.d_sp_enc=recipe['dff'];c.dff=recipe['dff'];c.loss_mul=recipe['loss_mul']
    c.checkpoint_dir=str(Path(unit)/'ckpt');Path(c.checkpoint_dir).mkdir(parents=True,exist_ok=True)
    c.exp_name='AUTHOR_JOINT_'+arm;c.callbacks_to_add=['modelcheckpoint','earlystopping']
    # Original Keras2.6 has no legacy namespace; tf_keras2.16 does.
    optimizers=k.optimizers.legacy if hasattr(k.optimizers,'legacy') else k.optimizers
    adam=getattr(optimizers,'Adam',None)
    if adam is None:
        # Keras2.6 exports optimizer_v2 through tensorflow.keras, not keras.optimizers.
        adam=tf.keras.optimizers.Adam
    c.optimizer=adam(c.lr)
    c.node_feature=inputs['features'];c.distance_matrix=inputs['degree'];c.node_neighbor=inputs['neighbors'];c.spatial_matrix=inputs['spatial']
    c.max_degree=int(np.max(c.distance_matrix))+1
    n=len(c.node_feature)
    if c.node_feature.shape!=(n,64) or c.node_neighbor.shape!=(n,c.n_graphs,c.n_neighbors):raise ValueError('Author network input geometry')
    if pm16.shape!=(n,16):raise ValueError('Network-specific PM axis required')
    tree=tree_class(c)
    if snapshot is not None:restore_fresh_snapshot(tree.model,snapshot)
    fresh=[w.copy() for w in tree.model.get_weights()]
    diagnostic=attach_joint(tree,pm16,arm,tf,k,permutation=permutation)
    # Training seed is set by caller after this complete graph, as in author main.
    return tree,diagnostic,fresh
