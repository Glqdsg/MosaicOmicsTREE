"""Fixed residual fusion head on the accepted PREMAX1 joint TREE/PM model."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from pm16_sage_refine5_candidate import build_candidate as build_premax
from pm16_sage_refine5_candidate import PROBE_ATOL, _finite_gradient, _compare_states

TASK_ID = 'TREE-PM16-PREMAX-FUSION15-20261026'
DESIGN_COMPLETE = True
ARMS = ('PREMAX1_FUSION_MLP1700',)
WIDTHS = (96, 16, 8, 4, 1)
INITIALIZER_SEEDS = (25011, 25012, 25013)


def candidate_spec(arm):
    if arm not in ARMS:
        raise ValueError('Unknown frozen candidate: ' + str(arm))
    return dict(arm=arm, width=16, depth=3, graph='PPI',
        self_loops='native_add_self_loops', changed_layers=[1],
        added_parameters=3508, graph_parameters=1808, final_mlp_parameters=1700,
        extra_vs_MAX3=1956, extra_vs_PREMAX1=1700,
        first_message_projection='relu_before_max', merge='original_add',
        use_bias=False, readout_initializer='zeros', layer_seeds=[42,43,44],
        head_widths=list(WIDTHS), head_activation='gelu', head_seeds=list(INITIALIZER_SEEDS),
        control_arm='SAGE_PREMAX1', joint_training=True)


def _head(x, keras, tf):
    layers=[]
    for i, width in enumerate(WIDTHS[1:]):
        last=i==3
        layer=keras.layers.Dense(width, use_bias=False,
            kernel_initializer='zeros' if last else keras.initializers.GlorotUniform(seed=INITIALIZER_SEEDS[i]),
            activation=None if last else tf.nn.gelu,
            name='fusion_head_readout' if last else 'fusion_head_hidden_'+str(i+1))
        x=layer(x); layers.append(layer)
    return x,layers


def build_candidate(original, edges, actual_arm, *args, **kwargs):
    spec=candidate_spec(actual_arm)
    tree, _, fresh=build_premax(original, edges, 'SAGE_PREMAX1', *args, **kwargs)
    keras,tf=args[5],args[6]
    base=tree.model
    before=[(v,np.array(v.numpy(),copy=True)) for v in base.weights]
    classifier=base.get_layer('binary_classifier')
    if keras.activations.serialize(classifier.activation)!='linear':
        raise ValueError('Expected native pre-sigmoid classifier')
    t=classifier.input
    p=base.get_layer('module_pm_gather').output
    h3=base.get_layer('pm_sage_readout').input
    if [tuple(v.shape[1:]) for v in (t,p,h3)]!=[(64,),(16,),(16,)]:
        raise ValueError('Aligned center TREE64/PM16/PREMAX16 required')
    x=keras.layers.Concatenate(name='fusion_head_features')([t,p,h3])
    residual,layers=_head(x,keras,tf)
    logit=base.get_layer('refine_joint_logit').output
    residual=tf.cast(residual,logit.dtype)
    joined=keras.layers.Add(name='premax_fusion_joint_logit')([logit,residual])
    probability=keras.layers.Activation('sigmoid',name='premax_fusion_probability')(joined)
    model=keras.Model(base.inputs,probability)
    if model.count_params()-base.count_params()!=1700:
        raise ValueError('Head must add exactly1700 parameters')
    for v,expected in before: np.testing.assert_array_equal(v.numpy(),expected)
    if not all(layer.trainable for layer in model.layers if layer.weights):
        raise ValueError('All original and new branches must remain trainable')
    model.compile(optimizer=tree.config.optimizer,loss=tree.weight_loss,metrics=['acc'])
    tree.model=model
    tree.pm16_fusion_base_model=base
    tree.pm16_fusion_head_layers=layers
    tree.pm16_fusion_features=x
    tree.pm_refine_spec=spec
    tree.pm16_fusion_diagnostic=keras.Model(base.inputs,[base.output,probability,residual,h3])
    return tree,tree.pm16_fusion_diagnostic,fresh


def _head_gradient_probe(model,layers,x,y,loss_fn,tf,optimizer):
    steps=[]
    for step in range(2):
        with tf.GradientTape() as tape:
            prediction=model(x,training=True)
            loss=tf.reduce_mean(loss_fn(y,prediction))
        variables=model.trainable_weights; grads=tape.gradient(loss,variables)
        mags=[_finite_gradient(tf,g) for g in grads]
        by_id={id(v):m for v,m in zip(variables,mags)}
        norms=[by_id[id(layer.kernel)] for layer in layers]
        if not np.isfinite(float(loss.numpy())) or norms[-1]<=0 or (step==1 and any(v<=0 for v in norms)):
            raise ValueError('Residual head two-step gradient failure: '+str(norms))
        optimizer.apply_gradients(zip(grads,variables))
        steps.append(dict(step=step+1,loss=float(loss.numpy()),head_gradient_max=norms))
    return steps


def component_gpu_probe(tf,keras,tempdir):
    # Label-free synthetic head smoke; real graph semantics reuse the frozen
    # accepted PREMAX implementation, checked again in each real FIT probe.
    x=np.arange(6*96,dtype=np.float32).reshape(6,96)/512
    inp=keras.Input(shape=(96,)); residual,layers=_head(inp,keras,tf)
    prob=keras.layers.Activation('sigmoid')(residual)
    model=keras.Model(inp,prob)
    if model.count_params()!=1700: raise ValueError('Head parameter count')
    np.testing.assert_array_equal(model(x).numpy(),np.full((6,1),.5,np.float32))
    labels=tf.constant([[0.],[1.],[0.],[0.],[1.],[0.]])
    from keras.optimizer_v2.gradient_descent import SGD
    steps=_head_gradient_probe(model,layers,x,labels,keras.losses.binary_crossentropy,tf,SGD(1e-4))
    expected=model(x).numpy(); path=Path(tempdir)/'head.h5';model.save_weights(str(path))
    for l in layers:l.kernel.assign(tf.zeros_like(l.kernel))
    model.load_weights(str(path));np.testing.assert_allclose(model(x).numpy(),expected,rtol=0,atol=PROBE_ATOL)
    return dict(status='PASS',parameters=1700,initial_residual_zero=True,steps=steps,h5_replay=True)


def full_model_two_step_probe(tree,diagnostic,fit_ids,fit_labels,tf,keras,tempdir):
    graph=tree.pm_refine_graph
    ids=np.asarray(fit_ids).reshape(-1); labels=np.asarray(fit_labels).reshape(-1)
    pm=graph.pm.numpy()
    if len(ids)!=len(labels) or np.min(pm)<0:raise ValueError('FIT/nonnegative PM identity')
    usable=np.flatnonzero(np.any(pm[ids]!=0,axis=1))[:32]
    if len(usable)<2:raise ValueError('Insufficient nonzero FIT inputs')
    x=tf.constant(ids[usable,None],tf.int32);y=tf.constant(labels[usable,None],tf.float32)
    # All outputs share the native stochastic TREE pass; there is no second TREE call.
    values=diagnostic(x,training=False)
    np.testing.assert_array_equal(values[0].numpy(),values[1].numpy())
    np.testing.assert_array_equal(values[2].numpy(),np.zeros_like(values[2].numpy()))
    from pm16_max_depth_candidate import graph_layer as baseline_class
    baseline=baseline_class(tf,keras)(pm,graph.adj.indices.numpy(),3);baseline(x)
    for a,b in zip(baseline.sage_layers,graph.layers_sage):a.kernel.assign(b.kernel)
    hidden_match=_compare_states(graph(x),baseline(x))
    extras=[v for l in graph.extra_layers for v in l.trainable_weights]
    group_ids={
        'TREE':{id(v) for v in tree.pm_refine_base_model.trainable_weights if 'module_linear' not in v.name},
        'L':{id(v) for v in tree.pm_refine_base_model.get_layer('module_linear').trainable_weights},
        'graph_readout':{id(v) for v in tree.model.get_layer('pm_sage_readout').trainable_weights},
        'premax':{id(v) for v in extras},
        'head_readout':{id(tree.pm16_fusion_head_layers[-1].kernel)},
    }
    for i,l in enumerate(tree.pm16_fusion_head_layers[:-1]): group_ids['head_hidden_'+str(i)]={id(l.kernel)}
    steps=[]
    for step in range(2):
        with tf.GradientTape() as tape:
            prediction=tree.model(x,training=True); loss=tf.reduce_mean(tree.weight_loss(y,prediction))
        variables=tree.model.trainable_weights;grads=tape.gradient(loss,variables)
        mags=[_finite_gradient(tf,g) for g in grads]
        groups={name:max((m for v,m in zip(variables,mags) if id(v) in group),default=0.) for name,group in group_ids.items()}
        required=['TREE','L','graph_readout','head_readout'] if step==0 else ['premax','head_hidden_0','head_hidden_1','head_hidden_2']
        if any(groups[k]<=0 for k in required):raise ValueError('Required gradient group zero: '+str(groups))
        tree.model.optimizer.apply_gradients(zip(grads,variables))
        steps.append(dict(step=step+1,loss=float(loss.numpy()),gradient_max=groups))
    path=Path(tempdir)/'joint.h5';weights=[v.numpy().copy() for v in tree.model.weights]
    hidden=[v.numpy().copy() for v in graph(x)]
    tree.model.save_weights(str(path))
    for l in tree.pm16_fusion_head_layers:l.kernel.assign(tf.zeros_like(l.kernel))
    for v in extras:v.assign(tf.zeros_like(v))
    tree.model.load_weights(str(path))
    for v,expected in zip(tree.model.weights,weights):np.testing.assert_array_equal(v.numpy(),expected)
    _compare_states(graph(x),hidden)
    return dict(status='PASS',fit_probe_count=len(usable),hidden_initial_max_abs=hidden_match,
        zero_head_same_forward=True,steps=steps,h5_weights_and_hidden_replay=True,atol=PROBE_ATOL,
        stochastic_TREE_output_replay_required=False)
