ztlearn.dl.layers.transformer package
=====================================

The package holds the pieces that turn self-attention into a transformer: ``FeedForward``,
``TransformerBlock``, ``MixtureOfExperts``, ``PositionalEmbedding`` and ``PositionalEncoding``. All five take an input of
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
``sin(t / 10000^(2i / D))`` and ``cos(t / 10000^(2i / D))`` and has no parameters, so it accepts any length. Both layers have the incremental mode of ``MultiHeadAttention``
(``start_cache()``, ``stop_cache()`` and ``cached_length``, inference only): while it is on, a ``forward`` of ``t``
positions adds the rows ``L .. L + t - 1`` of the table, where ``L`` is ``cached_length``, and ``PositionalEmbedding``
still raises ``ValueError`` beyond ``max_length``::

    model = Sequential()
    model.add(Embedding(vocabulary, 16, input_length = 6))
    model.add(PositionalEmbedding())
    model.add(TransformerBlock(2, causal = True))
    model.add(TransformerBlock(2, causal = True))
    model.add(Dense(vocabulary))

``MixtureOfExperts`` replaces the feed-forward network by several of them (the experts) and a gate that
weights them per position. Its sublayers are ``gate`` (``Dense(num_experts)``) and ``expert_0`` ...
``expert_<E-1>`` (each a ``FeedForward``). The output is ``sum_i w[i] * expert_i(x)`` with ``w`` the softmax
of the gate scores. With ``top_k = k`` only the ``k`` experts with the largest scores at a position get a
weight (the softmax is taken over those ``k``, the lower index first on a tie) and the others get exactly 0;
the choice of the kept set is a constant and gets no gradient. ``gate_weights`` holds the weights of the last
forward pass as a plain array of shape ``(..., num_experts)`` (``None`` before the first pass), which shows
which experts are used. Every expert is computed for every position; sparse dispatch and a load-balancing
loss are left out.

``TransformerBlock`` takes a ``feed_forward`` argument: a layer instance that is used as the sublayer
``feed_forward`` in place of the default ``FeedForward``. It must keep the input shape, and ``units`` and
``activation`` of the block must then be left at their defaults::

    block = TransformerBlock(4, causal = True, feed_forward = MixtureOfExperts(8, top_k = 2))

``TransformerBlock.forward(inputs, training = False, mask = None)`` takes an optional key ``mask`` of shape ``(batch, T)``
(non-zero: real, 0: padding), passed to the ``attention`` sublayer (see ``MultiHeadAttention``). ``DecoderBlock.forward([x, context],
training = False, context_mask = None)`` takes an optional ``context_mask`` of shape ``(batch, S)``, passed to its
``cross_attention`` sublayer; its own attention gets no padding mask (targets are padded on the right and the causal mask is enough).

``TransformerBlock`` also takes ``rotary = False``. With ``rotary = True`` the block's ``MultiHeadAttention`` sublayer is
built with ``rotary = True`` and rotates the query and key of each head by position (RoFormer, Su et al., 2021), so
scores depend on the distance between positions. It adds no parameter.

``DecoderBlock(num_heads, units = None, activation = 'gelu', dropout = 0.0, causal = True, normalization = 'layer')`` is a
two-input block: it takes the pair ``[x, context]`` (``x`` of shape ``(batch, T, D)``, the context of shape ``(batch, S, C)``)
and returns ``(batch, T, D)``. It is a pre-norm block with a cross-attention step between self-attention and the feed-forward
network::

    a = x + drop_1(attention(norm_1(x)))
    b = a + drop_2(cross_attention([norm_2(a), context]))
    y = b + drop_3(feed_forward(norm_3(b)))

Its sublayers are ``norm_1``, ``attention`` (a causal ``MultiHeadAttention``), ``norm_2``, ``cross_attention`` (a ``CrossAttention``),
``norm_3`` and ``feed_forward``, plus ``dropout_1`` to ``dropout_3`` when ``dropout > 0``; the block holds no parameter of its own.
The context is used as given, it is not normalised. ``attention_weights`` and ``cross_attention_weights`` give the weights of the
two attention sublayers (``None`` before the first pass). ``backward`` returns the list ``[grad_x, grad_context]``; when several blocks
get the same context the caller adds their context gradients. Being a two-input layer, it is used from the ``forward`` of a composite
layer or directly: ``Sequential``, ``Stack`` and ``Residual`` do not take it.

``EncoderDecoder(source_vocab, target_vocab, source_length, embedding_dim, num_layers, num_heads, units = None, activation = 'gelu', dropout = 0.0, normalization = 'layer', positional = 'learned')``
is the encoder-decoder transformer of Vaswani et al., 2017 (arXiv 1706.03762) as one layer. Its input is an array of integer
tokens ``(batch, S + t)``: the ``S = source_length`` source tokens followed by the ``t`` decoder input tokens (the target
shifted right by one; ``seq2seq_pairs`` builds them). Its output is ``(batch, t, embedding_dim)``. The sublayers, in order, are
``source_embedding``, ``source_positions`` (``PositionalEmbedding`` for ``positional = 'learned'``, ``PositionalEncoding`` for
``'sinusoidal'``), ``encoder_1`` ... ``encoder_n`` (non-causal ``TransformerBlock`` layers), ``encoder_norm``,
``target_embedding``, ``target_positions`` and ``decoder_1`` ... ``decoder_n`` (causal ``DecoderBlock`` layers); the layer holds
no parameter of its own. ``encode(source)`` returns the memory ``(batch, S, D)`` of the source tokens, ``decode(target, memory)``
returns the decoder output for the target tokens so far, and ``forward`` is ``decode(inputs[:, S:], encode(inputs[:, :S]))``.
The hand-written ``backward`` runs the decoder blocks in reverse, adds their gradients for the memory and sends the sum back
through ``encoder_norm`` and the encoder. The layer is used by ``Transformer`` (see ``ztlearn.dl.models``), which adds the
final normalisation and the output ``Dense`` layer; it has no key and value cache.

``EncoderDecoder(..., input_shape = None, pad_token = None)``: with a ``pad_token`` (a whole number inside both vocabularies, one id
for the source and the target) ``encode`` builds the source mask ``source != pad_token``, remembers it, and gives it as ``mask`` to every
encoder block; ``decode(target, memory, training = False, source_mask = None)`` gives the given mask, or the remembered one, as
``context_mask`` to every decoder block. Sources are padded on the right and every row needs one real token. A pad token adds no
parameter and, without it, nothing changes.

``AddNorm(layer, dropout = 0.0, normalization = 'layer')`` is the "Add & Norm" box of figure 1 of Vaswani et al., 2017
(arXiv 1706.03762): a residual connection around another layer followed by a normalisation (post-norm),
``y = norm(x + drop(sublayer(x)))``. It is what lets a transformer be written one box per ``model.add`` line::

    model.add(AddNorm(MultiHeadAttention(4)))   # Multi-Head Attention, Add & Norm
    model.add(AddNorm(FeedForward(256)))        # Feed Forward, Add & Norm

Its sublayers are ``sublayer`` (the given layer, which must keep the shape of its input), ``norm`` (``LayerNormalization``, or
``RMSNorm`` for ``normalization = 'rms'``) and ``dropout`` when ``dropout > 0``; the box holds no parameter of its own, so the
parameters are named like ``addnorm_1/sublayer/query/weights``. Around ``CrossAttention`` it is a two-input layer: the class attribute
``takes_context`` (``False`` on ``Layer``, ``True`` on ``CrossAttention`` and ``DecoderBlock``, and on an ``AddNorm`` that of its layer)
says that ``forward`` takes the pair ``[x, context]`` and ``backward`` returns ``[grad_x, grad_context]``. Such layers are accepted by a
``Sequential`` built with ``context = <another Sequential>`` (see ``ztlearn.dl.models``). ``AddNorm`` has a hand-written ``backward`` and no
cache interface (the cache of a wrapped attention layer is reached through ``Sequential.all_layers()``).

Submodules
----------

ztlearn.dl.layers.transformer.addnorm module
--------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.addnorm
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.transformer.encoder\_decoder module
-----------------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.encoder_decoder
    :members:
    :undoc-members:
    :show-inheritance:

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

ztlearn.dl.layers.transformer.decoder module
--------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.decoder
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.layers.transformer.mixture module
--------------------------------------------

.. automodule:: ztlearn.dl.layers.transformer.mixture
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
