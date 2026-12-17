ztlearn.dl.layers package
=========================

Subpackages
-----------

.. toctree::

    ztlearn.dl.layers.attention
    ztlearn.dl.layers.recurrent
    ztlearn.dl.layers.transformer

Composite layers
----------------

A layer can contain other layers, its *sublayers*. A composite layer registers them from its
``create_parameters`` with ``build_sublayer(short_name, layer, input_shape)``, which names the
sublayer ``<layer name>/<short name>``, hands it the model's initializer, builds it and returns it.
The parameters of a sublayer are named ``<layer name>/<short name>/<parameter>``, and
``parameters()`` of the composite returns its own parameters followed by those of its sublayers.
``sublayers()`` gives the direct sublayers and ``iter_layers()`` the layer and all its descendants;
``Sequential.all_layers()`` does the same for a model. Setting ``trainable`` on a composite sets it on
every descendant. Saving and loading weights and the release of the autodiff engines cover nested layers.

``Stack`` applies its layers in order and ``Residual`` returns its input plus the output of that chain
(He et al., 2015, arXiv 1512.03385), so the chain must give back the input shape. Inside a container a
layer with an ``activation`` argument is followed by its ``Activation`` layer, as in ``Sequential.add``::

    model = Sequential()
    model.add(Dense(8, input_shape = (6,)))
    model.add(Residual(Dense(8, activation = 'relu'), Dense(8)))

The block is named ``residual_1``; its children are ``residual_1/dense_1``, ``residual_1/activation_1``
and ``residual_1/dense_2``, and its parameters are ``residual_1/dense_1/weights`` and so on. A custom
composite, which combines its sublayers in its own ``forward``, is written the same way::

    class Pair(Layer):
        def create_parameters(self):
            self.build_sublayer('first',  Dense(4), self.input_shape)
            self.build_sublayer('second', Dense(4), (4,))

        def forward(self, inputs, training = False):
            return self.sublayers()[1].forward(self.sublayers()[0].forward(inputs, training), training)

A layer given to ``build_sublayer`` must not have an ``activation`` argument; put it in a ``Stack``.
Without a ``backward`` the composite trains in the ``auto`` differentiation mode only.

Dense and attention layers
--------------------------

``Dense`` applies its weights to the last axis of an input of any rank from 2, so a ``(batch, time, features)``
array is projected feature by feature; its ``output_shape`` is ``input_shape[:-1] + (units,)``. ``Attention`` and
``MultiHeadAttention`` (package ``ztlearn.dl.layers.attention``; Vaswani et al., 2017, arXiv 1706.03762) are
self-attention layers built from ``Dense`` sublayers named ``query``, ``key``, ``value`` (and ``output``); the
optional causal mask keeps a position from attending to later ones.

Normalization layers and activations
------------------------------------

``LayerNormalization`` and ``RMSNorm`` normalize over the last axis of an input of rank 2 or more, with
parameters of shape ``(features,)`` and ``eps`` inside the square root (Ba et al., 2016, arXiv 1607.06450;
Zhang and Sennrich, 2019, arXiv 1910.07467). ``RMSNorm`` has a gain ``gamma`` and no bias. They work in
both differentiation modes and on both backends. ``LayerNormalization1D`` is unchanged.

The activations ``GELU`` (``'gelu'``, exact form ``x * Phi(x)``; Hendrycks and Gimpel, 2016, arXiv 1606.08415)
and ``SiLU`` (``'silu'`` and ``'swish'``, ``x * sigmoid(x)``; Elfwing et al., 2017, arXiv 1702.03118) can be
used wherever an activation name is accepted.

Submodules
----------

ztlearn.dl.layers.base module
-----------------------------

.. automodule:: ztlearn.dl.layers.base
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.containers module
-----------------------------------

.. automodule:: ztlearn.dl.layers.containers
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.convolutional module
--------------------------------------

.. automodule:: ztlearn.dl.layers.convolutional
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.core module
-----------------------------

.. automodule:: ztlearn.dl.layers.core
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.embedding module
----------------------------------

``Embedding`` maps token ids to vectors. ``TiedDense(source)`` is the output layer that uses the transposed weights of
an ``Embedding`` as its output matrix (weight tying): it owns no parameter and no bias, and its gradient for the shared
matrix reaches the ``Embedding`` through its ``tied_gradient`` attribute, where ``Embedding.backward`` adds it to its own.

.. automodule:: ztlearn.dl.layers.embedding
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.normalization module
--------------------------------------

.. automodule:: ztlearn.dl.layers.normalization
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.pooling module
--------------------------------

.. automodule:: ztlearn.dl.layers.pooling
    :members:
    :undoc-members:
    :show-inheritance:


Module contents
---------------

.. automodule:: ztlearn.dl.layers
    :members:
    :undoc-members:
    :show-inheritance:
