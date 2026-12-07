"""Frozen 2R/3R Spektral max candidates; the original TREE+L stays trainable."""

from __future__ import annotations

import numpy as np


TASK_ID = "TREE-PM16-MAX-DEPTH24-20261024"
ARMS = (
    "MAX2R_PPI_L",
    "MAX2R_SELF_L",
    "MAX3R_PPI_L",
    "MAX3R_SELF_L",
)
DEPTH_BY_ARM = {
    "MAX2R_PPI_L": 2,
    "MAX2R_SELF_L": 2,
    "MAX3R_PPI_L": 3,
    "MAX3R_SELF_L": 3,
}
PARAMETERS_BY_DEPTH = {2: 1040, 3: 1552}
INITIALIZER_SEEDS = (42, 43, 44)


def candidate_spec(arm: str) -> dict:
    if arm not in DEPTH_BY_ARM:
        raise ValueError(f"Candidate arm must be one of {ARMS}")
    depth = DEPTH_BY_ARM[arm]
    return {
        "arm": arm,
        "depth": depth,
        "graph": "PPI" if "_PPI_" in arm else "SELF",
        "added_parameters": PARAMETERS_BY_DEPTH[depth],
        "layer_seeds": list(INITIALIZER_SEEDS[:depth]),
    }


def validate_candidate(arm: str, underlying_author_arm: str) -> None:
    candidate_spec(arm)
    if underlying_author_arm != "L":
        raise ValueError("The original jointly trained L arm is required")


def edges_for_arm(edges, arm: str) -> np.ndarray:
    spec = candidate_spec(arm)
    value = np.asarray(edges)
    if value.ndim != 2 or value.shape[1] != 2 or value.dtype.kind not in "iu":
        raise ValueError("PPI edges must be an integer (E, 2) source-to-target array")
    if spec["graph"] == "SELF":
        return np.empty((0, 2), dtype=np.int64)
    return value.astype(np.int64, copy=False)


def graph_layer(tf, keras):
    """Return a full-PPI residual stack using only native Spektral graph layers."""
    from spektral.layers import GraphSageConv

    class FullPMDepthGraph(keras.layers.Layer):
        def __init__(self, pm, edges, depth, **kwargs):
            super().__init__(**kwargs)
            pm = np.asarray(pm, dtype=np.float32)
            edges = np.asarray(edges)
            if pm.ndim != 2 or pm.shape[1] != 16 or not np.isfinite(pm).all():
                raise ValueError("PM input must be finite with shape (N, 16)")
            if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
                raise ValueError("Graph edges must be integer (E, 2) source-to-target pairs")
            if edges.size and (edges.min() < 0 or edges.max() >= len(pm)):
                raise ValueError("Graph edge node index is out of range")
            if depth not in (2, 3):
                raise ValueError("Only the frozen two- and three-layer stacks are supported")

            self.pm = tf.constant(pm, dtype=tf.float32)
            self.nodes = int(len(pm))
            self.depth = int(depth)
            self.adj = tf.sparse.reorder(
                tf.SparseTensor(
                    indices=edges.astype(np.int64, copy=False),
                    values=np.ones(len(edges), dtype=np.float32),
                    dense_shape=(self.nodes, self.nodes),
                )
            )
            self.sage_layers = [
                GraphSageConv(
                    channels=16,
                    aggregate="max",
                    use_bias=False,
                    kernel_initializer=keras.initializers.GlorotUniform(
                        seed=INITIALIZER_SEEDS[index]
                    ),
                    name=f"sage_depth_{index + 1}",
                )
                for index in range(self.depth)
            ]

        def call(self, ids):
            h = self.pm
            states = []
            for index, layer in enumerate(self.sage_layers):
                transformed = layer([h, self.adj])
                h = transformed if index == 0 else h + transformed
                states.append(h)
            ids = tf.squeeze(tf.cast(ids, tf.int32), axis=1)
            tf.debugging.assert_greater_equal(ids, 0)
            tf.debugging.assert_less(ids, self.nodes)
            return (tf.gather(h, ids), *states)

    return FullPMDepthGraph


def build_candidate(original, edges, actual_arm, *args, **kwargs):
    """Wrap the unchanged author L builder with the frozen residual stack."""
    if len(args) <= 8:
        raise ValueError("Expected the native builder's L arm and PM16 arguments")
    validate_candidate(actual_arm, args[7])
    spec = candidate_spec(actual_arm)
    tree, _, fresh_core_weights = original(*args, **kwargs)
    keras, tf, pm = args[5], args[6], args[8]
    native = tree.model
    original_weights = {
        variable.name: np.array(variable.numpy(), copy=True)
        for variable in native.weights
    }

    graph_edges = edges_for_arm(edges, actual_arm)
    graph = graph_layer(tf, keras)(
        pm,
        graph_edges,
        spec["depth"],
        name="pm_sage_graph",
    )
    graph_outputs = graph(native.inputs[0])
    encoded, *residual_states = graph_outputs
    original_logit = native.get_layer("joint_logit").output
    delta = keras.layers.Dense(
        1,
        use_bias=False,
        kernel_initializer="zeros",
        name="pm_sage_readout",
    )(encoded)
    joined = keras.layers.Add(name="max_depth_joint_logit")([original_logit, delta])
    probability = keras.layers.Activation("sigmoid", name="max_depth_probability")(joined)
    model = keras.Model(native.inputs, probability)
    expected_added = PARAMETERS_BY_DEPTH[spec["depth"]]
    if model.count_params() - native.count_params() != expected_added:
        raise ValueError(f"Expected exactly {expected_added} added parameters")
    for variable in native.weights:
        np.testing.assert_array_equal(variable.numpy(), original_weights[variable.name])
    if not all(layer.trainable for layer in model.layers if layer.weights):
        raise ValueError("Every weighted author and candidate layer must remain trainable")

    model.compile(optimizer=tree.config.optimizer, loss=tree.weight_loss, metrics=["acc"])
    tree.model = model
    diagnostic = keras.Model(
        native.inputs,
        [
            tf.math.sigmoid(original_logit),
            probability,
            delta,
            *residual_states,
        ],
    )
    return tree, diagnostic, fresh_core_weights
