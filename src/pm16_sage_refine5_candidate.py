"""C-reviewed four-arm SAGE refinements over the original author TREE+L path."""
from __future__ import annotations

import numpy as np

TASK_ID = "TREE-PM16-SAGE-REFINE5-20261026"
DESIGN_COMPLETE = True
ARMS = ("SAGE_CONCAT16", "SAGE_SUM_POST2LIN", "SAGE_PREMAX1", "SAGE_POSTMAX1")
BASE_GRAPH_PARAMETERS = 1552
INITIALIZER_SEEDS = (42, 43, 44)


def candidate_spec(arm):
    if arm not in ARMS:
        raise ValueError("Unknown frozen candidate arm: " + str(arm))
    concat_direction = arm in ARMS[:2]
    return dict(
        arm=arm, width=16, depth=3, graph="PPI", self_loops="native_add_self_loops",
        changed_layers=[2, 3] if concat_direction else [1],
        added_parameters=2576 if concat_direction else 1808,
        extra_vs_MAX3=1024 if concat_direction else 256,
        control_arm={"SAGE_CONCAT16": "SAGE_SUM_POST2LIN", "SAGE_PREMAX1": "SAGE_POSTMAX1"}.get(arm),
        merge={"SAGE_CONCAT16": "concat_linear", "SAGE_SUM_POST2LIN": "sum_two_linear",
               "SAGE_PREMAX1": "original_add", "SAGE_POSTMAX1": "original_add"}[arm],
        first_message_projection="relu_before_max" if arm == "SAGE_PREMAX1" else
            "relu_after_max" if arm == "SAGE_POSTMAX1" else "native_unprojected",
        extra_initializer="identity", use_bias=False, readout_initializer="zeros",
        layer_seeds=list(INITIALIZER_SEEDS), joint_training=True,
    )


def graph_layer(tf, keras):
    from spektral.layers import GraphSageConv

    class IdentityDense(keras.layers.Dense):
        # Evaluate the same trainable matrix as I + (W-I). The identity path
        # stays exact even when the GPU matmul uses reduced-mantissa TF32.
        def call(self, inputs):
            eye = tf.eye(16, dtype=self.kernel.dtype)
            value = inputs + tf.matmul(inputs, self.kernel - eye)
            return self.activation(value) if self.activation is not None else value

    class ConcatDense(keras.layers.Dense):
        def call(self, inputs):
            eye = tf.eye(16, dtype=self.kernel.dtype)
            fixed = tf.concat([eye, eye], axis=0)
            return inputs[..., :16] + inputs[..., 16:] + tf.matmul(inputs, self.kernel - fixed)

    class PreMaxFirst(GraphSageConv):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.pool_projection = IdentityDense(
                16, use_bias=False, activation="relu",
                kernel_initializer=keras.initializers.Identity(), name="refine_premax_projection",
            )

        def message(self, x, **kwargs):
            return self.pool_projection(self.get_sources(x))

    class PostMaxFirst(GraphSageConv):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.pool_projection = IdentityDense(
                16, use_bias=False, activation="relu",
                kernel_initializer=keras.initializers.Identity(), name="refine_postmax_projection",
            )

        def aggregate(self, messages, **kwargs):
            return self.pool_projection(super().aggregate(messages, **kwargs))

    class FullRefineGraph(keras.layers.Layer):
        def __init__(self, pm, edges, arm, **kwargs):
            super().__init__(**kwargs)
            self.spec = candidate_spec(arm)
            self.arm = arm
            pm = np.asarray(pm, dtype=np.float32)
            edges = np.asarray(edges)
            if pm.ndim != 2 or pm.shape[1] != 16 or not np.isfinite(pm).all():
                raise ValueError("Finite PM16 (N,16) is required")
            if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
                raise ValueError("Integer source-to-target sparse edges are required")
            if edges.size and (edges.min() < 0 or edges.max() >= len(pm)):
                raise ValueError("Graph edge index outside the bound node axis")
            self.pm = tf.constant(pm, dtype=tf.float32)
            self.nodes = int(len(pm))
            self.adj = tf.sparse.reorder(tf.SparseTensor(
                indices=edges.astype(np.int64, copy=False),
                values=np.ones(len(edges), dtype=np.float32),
                dense_shape=(self.nodes, self.nodes),
            ))
            first_type = PreMaxFirst if arm == "SAGE_PREMAX1" else PostMaxFirst if arm == "SAGE_POSTMAX1" else GraphSageConv
            self.layers_sage = [(first_type if i == 0 else GraphSageConv)(
                channels=16, aggregate="max", use_bias=False,
                kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
                name=f"sage_depth_{i + 1}",
            ) for i, seed in enumerate(INITIALIZER_SEEDS)]
            self.extra_layers = []
            self.merge_layers = []
            eye = np.eye(16, dtype=np.float32)
            if arm in ("SAGE_PREMAX1", "SAGE_POSTMAX1"):
                self.extra_layers.append(self.layers_sage[0].pool_projection)
            for layer in (2, 3) if arm in ARMS[:2] else ():
                if arm == "SAGE_CONCAT16":
                    projection = ConcatDense(
                        16, use_bias=False,
                        kernel_initializer=keras.initializers.Constant(np.concatenate([eye, eye], axis=0)),
                        name=f"refine_concat_{layer}",
                    )
                    self.merge_layers.append((projection,))
                    self.extra_layers.append(projection)
                else:
                    pair = tuple(IdentityDense(
                        16, use_bias=False, kernel_initializer=keras.initializers.Identity(),
                        name=f"refine_sum_{part}_{layer}",
                    ) for part in ("u", "v"))
                    self.merge_layers.append(pair)
                    self.extra_layers.extend(pair)

        def call(self, ids):
            h = self.pm
            states = []
            for index, sage in enumerate(self.layers_sage):
                propagated = sage([h, self.adj])
                if index == 0:
                    h = propagated
                elif self.arm == "SAGE_CONCAT16":
                    h = self.merge_layers[index - 1][0](tf.concat([h, propagated], axis=-1))
                elif self.arm == "SAGE_SUM_POST2LIN":
                    u, v = self.merge_layers[index - 1]
                    h = v(u(h + propagated))
                else:
                    h = h + propagated
                states.append(h)
            node_ids = tf.squeeze(tf.cast(ids, tf.int32), axis=1)
            tf.debugging.assert_greater_equal(node_ids, 0)
            tf.debugging.assert_less(node_ids, self.nodes)
            return (tf.gather(h, node_ids), *states)

        def first_aggregation(self):
            """Deterministic 0fit probe; use native self loops and native propagate."""
            from spektral.layers import ops
            return self.layers_sage[0].propagate(self.pm, ops.add_self_loops(self.adj))

    return FullRefineGraph


def build_candidate(original, edges, actual_arm, *args, **kwargs):
    spec = candidate_spec(actual_arm)
    if len(args) <= 8 or args[7] != "L":
        raise ValueError("Original jointly trained author L builder is required")
    tree, _, fresh = original(*args, **kwargs)
    keras, tf, pm = args[5], args[6], args[8]
    base = tree.model
    before = [(v, np.array(v.numpy(), copy=True)) for v in base.weights]
    graph = graph_layer(tf, keras)(pm, edges, actual_arm, name="pm_sage_graph")
    encoded, *states = graph(base.inputs[0])
    original_logit = base.get_layer("joint_logit").output
    delta = keras.layers.Dense(1, use_bias=False, kernel_initializer="zeros", name="pm_sage_readout")(encoded)
    delta = tf.cast(delta, original_logit.dtype)
    joined = keras.layers.Add(name="refine_joint_logit")([original_logit, delta])
    probability = keras.layers.Activation("sigmoid", name="refine_probability")(joined)
    model = keras.Model(base.inputs, probability)
    if model.count_params() - base.count_params() != spec["added_parameters"]:
        raise ValueError("Refinement parameter count mismatch")
    for variable, expected in before:
        np.testing.assert_array_equal(variable.numpy(), expected)
    if not all(layer.trainable for layer in model.layers if layer.weights):
        raise ValueError("TREE, PM16 linear, SAGE and all refinements must remain trainable")
    model.compile(optimizer=tree.config.optimizer, loss=tree.weight_loss, metrics=["acc"])
    tree.model = model
    tree.pm_refine_graph = graph
    tree.pm_refine_base_model = base
    tree.pm_refine_spec = spec
    diagnostic = keras.Model(base.inputs, [tf.math.sigmoid(original_logit), probability, delta, encoded])
    return tree, diagnostic, fresh


PROBE_ATOL = 1e-6


def _finite_gradient(tf, gradient):
    if gradient is None:
        raise ValueError('Disconnected trainable variable in refinement probe')
    value = gradient.values if isinstance(gradient, tf.IndexedSlices) else gradient
    array = value.numpy()
    if not np.isfinite(array).all():
        raise ValueError('Non-finite refinement gradient')
    return float(np.max(np.abs(array))) if array.size else 0.0


def _compare_states(actual, expected):
    differences = []
    for a, b in zip(actual, expected):
        av, bv = np.asarray(a), np.asarray(b)
        np.testing.assert_allclose(av, bv, rtol=0, atol=PROBE_ATOL)
        differences.append(float(np.max(np.abs(av - bv))))
    return differences


def component_gpu_probe(tf, keras, tempdir):
    """Unlabelled deterministic operator, initialization, gradient and H5 checks."""
    from pathlib import Path
    from pm16_max_depth_candidate import graph_layer as baseline_class
    path = Path(tempdir)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(17)
    pm = rng.uniform(.1, 2, (7, 16)).astype('float32')
    pm[0] = 0
    pm[1] = 0; pm[1, 0] = 2
    pm[2] = 0; pm[2, 1] = 2
    pm[4] = 0
    # Exact binary-representable isolated-node fixture tests self-loop semantics
    # without conflating CPU/GPU random-decimal matmul rounding.
    pm[5] = np.arange(1, 17, dtype=np.float32) / 8
    edges = np.array([[1, 0], [2, 0], [0, 1], [3, 2], [2, 3]], dtype='int64')
    ids = tf.constant(np.arange(len(pm))[:, None], dtype=tf.int32)
    baseline = baseline_class(tf, keras)(pm, edges, 3)
    expected = baseline(ids)
    cls = graph_layer(tf, keras)
    reports = {}
    # Diagnose direct identity matmul without changing global TF32/backbone settings.
    sample = tf.constant(rng.uniform(-2, 2, (7, 32)), dtype=tf.float32)
    fixed = tf.constant(np.concatenate([np.eye(16), np.eye(16)], axis=0), dtype=tf.float32)
    expected_sum = sample[:, :16] + sample[:, 16:]
    direct_gpu = tf.matmul(sample, fixed)
    with tf.device('/CPU:0'):
        direct_cpu = tf.matmul(sample, fixed)
    numerical = dict(direct_gpu_identity_error=float(tf.reduce_max(tf.abs(direct_gpu-expected_sum)).numpy()),
                     direct_cpu_identity_error=float(tf.reduce_max(tf.abs(direct_cpu-expected_sum)).numpy()),
                     stable_identity_evaluation='W0 plus trainable W-W0; full stored W and same derivative',
                     global_tf32_settings_changed=False)
    for arm in ARMS:
        graph = cls(pm, edges, arm)
        values = graph(ids)
        initial_difference = _compare_states(values, expected)
        native_max = np.stack([np.max(pm[np.unique(np.r_[i, edges[edges[:, 1] == i, 0]])], axis=0)
                               for i in range(len(pm))])
        np.testing.assert_allclose(graph.first_aggregation().numpy(), native_max, rtol=0, atol=PROBE_ATOL)
        for a, b in zip(graph.layers_sage, baseline.sage_layers):
            np.testing.assert_array_equal(a.kernel.numpy(), b.kernel.numpy())
        readout = keras.layers.Dense(1, use_bias=False, kernel_initializer='zeros')
        inp = keras.Input(shape=(1,), dtype='int32')
        output = readout(graph(inp)[0])
        model = keras.Model(inp, output)
        expected_count = candidate_spec(arm)['added_parameters']
        if model.count_params() != expected_count:
            raise ValueError('Synthetic parameter count differs from frozen design')
        optimizer = tf.keras.optimizers.SGD(.05)
        extras = [v for layer in graph.extra_layers for v in layer.trainable_weights]
        extra_ids = {id(v) for v in extras}
        step_reports = []
        for step in range(2):
            with tf.GradientTape() as tape:
                prediction = model(ids)
                target = tf.constant(np.linspace(.2, 1.3, len(pm))[:, None], dtype=tf.float32)
                loss = tf.reduce_mean(tf.square(prediction - target))
            gradients = tape.gradient(loss, model.trainable_weights)
            magnitudes = [_finite_gradient(tf, g) for g in gradients]
            extra_max = max(m for v, m in zip(model.trainable_weights, magnitudes) if id(v) in extra_ids)
            if step == 1 and extra_max <= 0:
                raise ValueError('Refinement parameters have no second-step gradient')
            optimizer.apply_gradients(zip(gradients, model.trainable_weights))
            step_reports.append(dict(step=step + 1, extra_gradient_max=extra_max))
        saved_states = [v.numpy().copy() for v in graph(ids)]
        saved_output = model(ids).numpy().copy()
        weight_path = path / (arm + '.h5')
        model.save_weights(str(weight_path))
        for v in extras:
            v.assign(tf.zeros_like(v))
        model.load_weights(str(weight_path))
        _compare_states(graph(ids), saved_states)
        np.testing.assert_allclose(model(ids).numpy(), saved_output, rtol=0, atol=PROBE_ATOL)
        zeros = cls(np.zeros_like(pm), edges, arm)
        for state in zeros(ids):
            np.testing.assert_array_equal(state.numpy(), np.zeros_like(state.numpy()))
        reports[arm] = dict(initial_hidden_max_abs=initial_difference,
                            parameters=model.count_params(), steps=step_reports,
                            native_self_loops=True, zero_pm_exact=True, h5_replay=True)
    pre = cls(pm, edges, 'SAGE_PREMAX1'); pre(ids)
    post = cls(pm, edges, 'SAGE_POSTMAX1'); post(ids)
    mixing = np.eye(16, dtype='float32'); mixing[1, 0] = 1
    pre.layers_sage[0].pool_projection.set_weights([mixing])
    post.layers_sage[0].pool_projection.set_weights([mixing])
    pre_value = pre.first_aggregation().numpy()
    post_value = post.first_aggregation().numpy()
    np.testing.assert_allclose([pre_value[0, 0], post_value[0, 0]], [2, 4], rtol=0, atol=PROBE_ATOL)
    for graph in (pre, post):
        aggregate = graph.first_aggregation().numpy()
        np.testing.assert_allclose(aggregate[5], np.maximum(pm[5] @ mixing, 0), rtol=0, atol=PROBE_ATOL)
        np.testing.assert_array_equal(aggregate[4], np.zeros(16))
    return dict(status='PASS', atol=PROBE_ATOL, arms=reports,
                numerical_identity_diagnostic=numerical,
                pre_post_counterexample=dict(pre=2.0, post=4.0, self_loop_included=True))


def full_model_two_step_probe(tree, diagnostic, fit_ids, fit_labels, tf, keras, tempdir):
    """Disposable preflight model; FIT only; never fit(), predict() or select epochs."""
    from pathlib import Path
    graph = tree.pm_refine_graph
    ids = np.asarray(fit_ids).reshape(-1)
    labels = np.asarray(fit_labels).reshape(-1)
    if len(ids) != len(labels) or not len(ids):
        raise ValueError('FIT axis mismatch')
    pm = graph.pm.numpy()
    if np.min(pm) < 0:
        raise ValueError('Identity PRE/POST initialization requires authenticated nonnegative raw PM')
    # Fixed, label-independent selection of nonzero FIT observations; no SELECT access.
    usable = np.flatnonzero(np.any(pm[ids] != 0, axis=1))[:32]
    if len(usable) < 2:
        raise ValueError('Insufficient nondegenerate FIT observations for gradient check')
    x = tf.constant(ids[usable, None], dtype=tf.int32)
    y = tf.constant(labels[usable, None], dtype=tf.float32)
    from pm16_max_depth_candidate import graph_layer as baseline_class
    edges = graph.adj.indices.numpy()
    baseline = baseline_class(tf, keras)(pm, edges, 3)
    baseline(x)
    for a, b in zip(baseline.sage_layers, graph.layers_sage):
        a.kernel.assign(b.kernel)
    initial_hidden = _compare_states(graph(x), baseline(x))
    extras = [v for layer in graph.extra_layers for v in layer.trainable_weights]
    extra_ids = {id(v) for v in extras}
    l_ids = {id(v) for v in tree.pm_refine_base_model.get_layer('module_linear').trainable_weights}
    readout_ids = {id(v) for v in tree.model.get_layer('pm_sage_readout').trainable_weights}
    base_ids = {id(v) for v in tree.pm_refine_base_model.trainable_weights} - l_ids
    steps = []
    for step in range(2):
        with tf.GradientTape() as tape:
            prediction = tree.model(x, training=True)
            loss = tf.reduce_mean(tree.weight_loss(y, prediction))
        variables = tree.model.trainable_weights
        gradients = tape.gradient(loss, variables)
        mags = [_finite_gradient(tf, g) for g in gradients]
        groups = {name: max((m for v, m in zip(variables, mags) if id(v) in group), default=0.0)
                  for name, group in [('TREE', base_ids), ('L', l_ids), ('readout', readout_ids), ('extra', extra_ids)]}
        required = ('TREE', 'L', 'readout') if step == 0 else ('extra',)
        if any(groups[name] <= 0 for name in required):
            raise ValueError('Zero required gradient group: ' + str(groups))
        tree.model.optimizer.apply_gradients(zip(gradients, variables))
        steps.append(dict(step=step + 1, gradient_max=groups, loss=float(loss.numpy())))
    path = Path(tempdir) / 'two_step.h5'
    original = [v.numpy().copy() for v in tree.model.weights]
    hidden = [v.numpy().copy() for v in graph(x)]
    tree.model.save_weights(str(path))
    for v in extras:
        v.assign(tf.zeros_like(v))
    tree.model.load_weights(str(path))
    for v, expected in zip(tree.model.weights, original):
        np.testing.assert_array_equal(v.numpy(), expected)
    _compare_states(graph(x), hidden)
    return dict(status='PASS', fit_probe_count=len(usable), hidden_initial_max_abs=initial_hidden,
                atol=PROBE_ATOL, steps=steps, h5_weights_and_hidden_replay=True,
                stochastic_TREE_output_replay_required=False)
