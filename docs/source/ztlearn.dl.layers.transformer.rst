ztlearn.dl.layers.transformer package
=====================================

The package holds the pieces that turn self-attention into a transformer: ``FeedForward``,
``TransformerBlock``, ``PositionalEmbedding`` and ``PositionalEncoding``. All four take an input of
shape ``(batch, time, features)`` and give back the same shape.

``FeedForward`` is the position-wise network ``output(activation(hidden(x)))``: two ``Dense`` sublayers
and an ``Activation`` sublayer, the hidden size defaulting to four times the number of features.

``TransformerBlock`` is a *pre-norm* block (Vaswani et al., 2017, arXiv 1706.03762, with the
normalisation placed before each sub-block as in GPT-2)::

    a = x + drop_1(attention(norm_1(x)))
    y = a + drop_2(feed_forward(norm_2(a)))

Its sublayers are ``norm_1``, ``attention`` (a ``MultiHeadAttention``), ``norm_2`` and ``feed_forward``,
plus ``dropout_1`` and ``dropout_2`` when ``dropout > 0``; the block holds no parameter of its own, so
the parameters are named like ``transformer_block_1/attention/query/weights``. ``normalization`` picks
``LayerNormalization`` (``'layer'``) or ``RMSNorm`` (``'rms'``), ``causal = True`` lets a position see
only itself and earlier positions, and ``attention_weights`` gives the weights of the last pass. Dropout
acts on the output of attention and of the feed-forward network, before each residual sum, and only in
training. The block has a hand-written ``backward`` and trains in both differentiation modes.

Attention cannot tell the order of its inputs, so position information is added in front of the blocks,
by one of two layers. ``PositionalEmbedding`` learns one vector per position (a ``(max_length, features)``
parameter, any pass up to ``max_length`` long). ``PositionalEncoding`` adds the fixed sinusoidal table
``sin(t / 10000^(2i / D))`` and ``cos(t / 10000^(2i / D))`` and has no parameters, so it accepts any length::

    model = Sequential()
    model.add(Embedding(vocabulary, 16, input_length = 6))
    model.add(PositionalEmbedding())
    model.add(TransformerBlock(2, causal = True))
    model.add(TransformerBlock(2, causal = True))
    model.add(Dense(vocabulary))

Submodules
----------

ztlearn.dl.layers.transformer.feedforward module
------------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.feedforward
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.transformer.block module
------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.block
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.transformer.positional module
-----------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.positional
    :members:
    :undoc-members:
    :show-inheritance:

Module contents
---------------

.. automodule:: ztlearn.dl.layers.transformer
    :members:
    :undoc-members:
    :show-inheritance:
