"""Public path adapter; model implementations are unchanged accepted sources."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'third_party/tree')]

def build_model(graph, pm16, edges, recipe, output, fold=0, snapshot=None):
    import tensorflow as tf
    import keras
    if (tf.__version__, keras.__version__) != ('2.6.2', '2.6.0'):
        raise RuntimeError('Reference model requires TensorFlow 2.6.2 and Keras 2.6.0')
    from config import ModelConfig
    from models import TREE
    from build_joint_author_tree import build
    from pm16_premax_fusion15_candidate import build_candidate
    return build_candidate(build, edges, 'PREMAX1_FUSION_MLP1700',
        ModelConfig, TREE, recipe, graph, Path(output), keras, tf, 'L', pm16,
        snapshot=snapshot, fold=fold)
