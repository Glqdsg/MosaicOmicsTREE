"""Small residual-head engineering test in the reference environment."""
import tempfile
from model import ROOT
import tensorflow as tf
import keras
from pm16_premax_fusion15_candidate import component_gpu_probe

if (tf.__version__, keras.__version__) != ('2.6.2', '2.6.0'):
    raise RuntimeError('Run in the documented reference environment')
with tempfile.TemporaryDirectory() as directory:
    result = component_gpu_probe(tf, keras, directory)
print(result)
print('Synthetic head only: not a full-graph or GPU admission result.')
