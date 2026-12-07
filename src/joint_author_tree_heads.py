"""Fresh TREE joint residuals; no cached/selected backbone or test access."""
import numpy as np

ARMS=('Z','L','LS','G0','G')

def attach_joint(wrapped,pm16,arm,tf,k,permutation=None):
    if arm not in ARMS or wrapped.config.training is not True:
        raise ValueError('Joint arm requires author training=True')
    core=wrapped.model
    classifier=core.get_layer('binary_classifier')
    h=classifier.input
    if h.shape[-1]!=64:raise ValueError('Expected native 64D classifier input')
    data=np.asarray(pm16)
    if data.ndim!=2 or data.shape[1]!=16 or not np.isfinite(data).all():raise ValueError('PM16 shape/finite')
    if arm=='LS':
        order=np.asarray(permutation)
        if order.dtype.kind not in 'iu' or not np.array_equal(np.sort(order),np.arange(len(data))):
            raise ValueError('Fixed label-free permutation required')
        data=data[order]
    config=classifier.get_config();config['activation']='linear'
    affine=k.layers.Dense.from_config(config)
    z=affine(h);affine.set_weights(classifier.get_weights())
    # Same backbone forward supplies both base logit and modified prediction.
    p=k.layers.Lambda(lambda ids:tf.gather(tf.constant(data,dtype=tf.float32),tf.squeeze(ids,axis=1)),name='module_pm_gather')(core.inputs[0])
    if arm=='Z':
        delta=k.layers.Lambda(lambda x:tf.zeros_like(x),name='module_zero')(z)
    elif arm in ('L','LS'):
        delta=k.layers.Dense(1,use_bias=False,kernel_initializer='zeros',name='module_linear')(p)
    else:
        a=k.layers.Dense(4,use_bias=False,kernel_initializer=k.initializers.GlorotUniform(seed=4101),name='module_h4')(h)
        b=k.layers.Dense(4,use_bias=False,kernel_initializer=k.initializers.GlorotUniform(seed=4102),name='module_p4')(p)
        mixed=(k.layers.Multiply(name='module_product') if arm=='G' else k.layers.Add(name='module_sum'))([a,b])
        delta=k.layers.Dense(1,use_bias=False,kernel_initializer='zeros',name='module_output')(mixed)
    pred=k.layers.Activation('sigmoid',name='joint_probability')(k.layers.Add(name='joint_logit')([z,delta]))
    model=k.Model(core.inputs,pred)
    diagnostic=k.Model(core.inputs,[tf.math.sigmoid(z),pred,delta])
    if not all(l.trainable for l in model.layers if l.weights):raise ValueError('Unexpected frozen weights')
    model.compile(optimizer=wrapped.config.optimizer,loss=wrapped.weight_loss,metrics=['acc'])
    wrapped.model=model
    return diagnostic

def restore_fresh_snapshot(core,weights):
    current=core.get_weights()
    if len(current)!=len(weights) or any(a.shape!=b.shape for a,b in zip(current,weights)):
        raise ValueError('Fresh backbone snapshot geometry')
    core.set_weights(weights)
    if not all(np.array_equal(a,b) for a,b in zip(core.get_weights(),weights)):
        raise ValueError('Fresh backbone snapshot changed')
