"""Train one supplied development fold using the accepted author fit method."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from model import build_model

def main():
    p = argparse.ArgumentParser()
    for key in ('graph', 'pm', 'edges', 'recipe', 'roles', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--fold', type=int, choices=range(10), default=0)
    p.add_argument('--initial', type=Path, help='Optional fresh w0,w1,... initialization NPZ')
    a = p.parse_args()
    with np.load(a.graph, allow_pickle=False) as z:
        graph = {k: z[k] for k in ('features', 'degree', 'neighbors', 'spatial')}
    pm, edges = np.load(a.pm, allow_pickle=False), np.load(a.edges, allow_pickle=False)
    recipe = json.loads(a.recipe.read_text())
    with np.load(a.roles, allow_pickle=False) as z:
        if set(z.files) != {'fit_ids', 'fit_labels', 'select_ids', 'select_labels'}:
            raise ValueError('Development-only role fields required')
        r = {k: z[k] for k in z.files}
    for role in ('fit', 'select'):
        ids, labels = r[role + '_ids'], r[role + '_labels']
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or labels.shape != ids.shape
                or len(np.unique(ids)) != len(ids) or set(labels) != {0, 1}
                or not ((ids >= 0) & (ids < len(pm))).all()):
            raise ValueError('Invalid development role')
    if np.intersect1d(r['fit_ids'], r['select_ids']).size:
        raise ValueError('FIT and SELECT must be disjoint')
    snapshot = None
    if a.initial:
        with np.load(a.initial, allow_pickle=False) as z:
            snapshot = [z['w' + str(i)] for i in range(len(z.files))]
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'log').mkdir()
    tree, _, _ = build_model(graph, pm, edges, recipe, output, a.fold, snapshot)
    from main import seed_tensorflow
    from author_validation_capture import install
    seed_tensorflow(42)
    install(tree, output)
    os.chdir(output)
    tree.fit(r['fit_ids'], r['fit_labels'][:, None],
             r['select_ids'], r['select_labels'][:, None])
    print('Completed supplied development fold; selected predictions and checkpoint:', output)

if __name__ == '__main__':
    main()
