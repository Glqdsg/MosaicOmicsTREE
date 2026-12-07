# TREE-PM16 (MosaicOmicsTREE)

Code for **Complementary single-cell expression and neighbourhood fusion improve cancer driver gene prioritization**.

TREE-PM16 supplements the original TREE representation with centre PM16 expression and PPI-neighbour expression. The accepted arm is `PREMAX1_FUSION_MLP1700`: 16 linear-expression parameters, 1,808 graph parameters and a 1,700-parameter residual head, **3,524 additional parameters** in total. The candidate metadata counts graph+head (3,508), excluding the 16-parameter linear branch. Both conventions refer to the same model.

## Installation

Use Linux x86_64 with Python 3.9 and the TensorFlow-2.6-compatible NVIDIA runtime for GPU training. Modern Keras 3 is not a drop-in replacement.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_synthetic.py
```

The smoke checks residual-head initialization, two gradient steps and H5 weight replay on synthetic data. Full-graph resource requirements depend on the supplied network.

## Source layout

- `src/pm16_premax_fusion15_candidate.py`: accepted residual-fusion model.
- `src/pm16_sage_refine5_candidate.py`: three-layer PM16 GraphSAGE branch and first-message projection.
- `src/pm16_max_depth_candidate.py`: reference depth implementation used by diagnostic checks.
- `src/build_joint_author_tree.py`, `joint_author_tree_heads.py`: native TREE+expression assembly.
- `model.py`: public import/path adapter to these implementations.
- `train.py`: one-fold development training adapter; calls the original `TREE.fit` and captures its existing validation prediction without adding a forward pass.
- `third_party/tree/`: original TREE source, distributed with its original MIT license.
- `SOURCE_PROVENANCE.json`: source-copy hashes and local release identity.

## Prepared input contract

Align every array to the same gene order before invoking the model:

| File | Keys / shape |
|---|---|
| `graph.npz` | `features` N×64, `degree` N×1, `neighbors` N×G×K, `spatial` N×G×1×K×K |
| `pm16.npy` | N×16, finite nonnegative expression summary; preserve frozen missing/zero convention |
| `edges.npy` | M×2 integer directed PPI entries, with both directions for an undirected graph; no added sampling |
| `roles.npz` | `fit_ids`, `fit_labels`, `select_ids`, `select_labels`; disjoint IDs, binary labels |
| `recipe.json` | Literal author-network recipe: `dataset`, `layers`, `lr`, `bz`, `channels`, `neighbors`, `dropout`, `dff`, `loss_mul` |
| `initial.npz` (optional) | Fresh initial weights `w0`, `w1`, ... for replay of an existing frozen initialization |

Network recipes can be extracted without executing the author's data loader using `src.author_network_protocol.author_configs(Path('third_party/tree/run.py'))`. In each recipe `neighbors` is **K, including the centre**. Raw downloads, PM16 preprocessing, gene alignment and the paper's frozen role exports must be prepared separately; this code release does not contain datasets, labels or checkpoints. Gensim is needed by the upstream eager imports; this prepared-input workflow does not invoke the legacy Node2vec preprocessing API.

```bash
python train.py --graph data/graph.npz --pm data/pm16.npy   --edges data/edges.npy --recipe data/recipe.json --roles data/roles.npz   --fold 0 --initial data/initial.npz --output output/fold0
```

Training preserves joint updates, seed 42, the author's weighted loss, 100-epoch cap, validation-AUROC selection, early stopping 20, learning-rate reduction and static `training=True` behavior. `selected_validation_predictions.npz` is the prediction used during checkpoint selection: it is a **development** result, not independent test performance. Exact historical score reproduction additionally requires the corresponding frozen inputs, initialization, dependency versions and execution configuration.

## Upstream citation and license

Please cite the TREE paper, *Interpretable identification of cancer genes across biological networks via transformer-powered graph representation learning*, alongside the TREE-PM16 manuscript. The upstream source retains its MIT notice in `third_party/tree/LICENSE`. No additional license is assigned here to the newly released project code.
