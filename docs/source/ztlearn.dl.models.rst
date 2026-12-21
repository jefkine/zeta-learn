ztlearn.dl.models package
=========================

Submodules
----------

GPT and generate
----------------

``GPT`` is a ``Sequential`` that builds a decoder-only transformer from a few sizes: an ``Embedding``, a
positional layer (``PositionalEmbedding`` for ``positional = 'learned'``, ``PositionalEncoding`` for
``'sinusoidal'``), an optional ``Dropout``, ``num_layers`` causal ``TransformerBlock`` layers, a final
``LayerNormalization`` (or ``RMSNorm``) and a ``Dense`` layer of ``vocab_size`` units. It maps integer tokens
``(N, T)`` to logits ``(N, T, vocab_size)``; the output is logits, not probabilities, and ``compile`` uses
``sparse_categorical_crossentropy`` unless another loss is given.

``GPT.generate(tokens, max_new_tokens, temperature = 1.0, top_k = None, use_cache = False)`` extends a prompt one token at a time
and returns a numpy int64 array holding the prompt followed by the new tokens. With ``temperature = 0`` it is
greedy: each step takes the largest logit. With ``temperature > 0`` it samples from the softmax of the logits
divided by ``temperature``, using the backend generator (``B.seed``); ``top_k`` keeps only the ``k`` largest
logits. Once the sequence is longer than ``max_length`` the context window slides: each step reads the last
``max_length`` tokens. The two integer decisions of ``generate`` live in ``decisions.py``.

``generate(..., use_cache = True)`` (a bool, default ``False``) keeps the keys and values of the positions already seen in
the attention layers (``start_cache()`` on the layers that have it, ``stop_cache()`` when done), feeds the prompt once and
then only the newest token at each step, and returns the same tokens as without the cache. The cache holds the whole
sequence, so while the sequence fits in ``max_length`` it is used; when the prompt is longer than ``max_length``, or at the
first step at which the context window slides past ``max_length``, generation continues without the cache. Every layer is
out of the incremental mode when ``generate`` returns or raises. ``benchmarks/gpt_generate.py`` times the two paths and
checks that their tokens are equal.

``GPT`` can build its blocks with a mixture of experts. ``num_experts = None`` (the default) gives plain feed-forward
blocks. With ``num_experts = E`` each block uses a ``MixtureOfExperts`` of ``E`` experts in place of the feed-forward
network, and ``units`` and ``activation`` configure each expert. ``expert_top_k`` (``None``: every expert contributes)
keeps only the ``expert_top_k`` best-scored experts per position; it needs ``num_experts`` and is at most
``num_experts``. It is not called ``top_k`` because ``generate`` has a ``top_k`` with another meaning (sampling among the
most likely tokens)::

    model = GPT(vocab_size, 64, 64, 2, 4, num_experts = 4, expert_top_k = 2)

``tie_weights = True`` ends the model in ``TiedDense`` on its ``Embedding`` instead of ``Dense(vocab_size)``, so the
embedding matrix is also the output matrix (weight tying) and the model has ``vocab_size * embedding_dim + vocab_size``
fewer parameters. It must be a bool; the default ``False`` keeps the model as it was::

    model = GPT(vocab_size, 64, 64, 2, 4, tie_weights = True)

``positional = 'rotary'`` adds no positional layer: every ``TransformerBlock`` is built with ``rotary = True`` and rotates
the query and key of each attention head by position (RoFormer, Su et al., 2021), so attention scores depend on the
distance between positions. The model has no positional parameter, and ``embedding_dim / num_heads`` must be even::

    model = GPT(vocab_size, 64, 64, 2, 4, positional = 'rotary')

Transformer and translate
-------------------------

``Transformer(source_vocab, target_vocab, source_length, target_length, embedding_dim, num_layers, num_heads, ...)`` is a
``Sequential`` for sequence-to-sequence tasks (Vaswani et al., 2017). It adds an ``EncoderDecoder`` layer, a final
``LayerNormalization`` (or ``RMSNorm``) and ``Dense(target_vocab)``. ``fit`` takes one input array, so the model input is
``(N, S + T)``: the ``S`` source tokens followed by the ``T`` decoder input tokens, the target shifted right by one and starting
with a start token. ``seq2seq_pairs(source, target, start_token)`` (``ztlearn.utils``) builds that array and the labels. The
model outputs logits ``(N, T, target_vocab)``, ``compile`` uses ``sparse_categorical_crossentropy`` by default, and the loss
reported by ``fit`` is summed over the ``T`` target positions::

    inputs, labels = seq2seq_pairs(source, target, start_token)
    model = Transformer(10, 10, 6, 6, 64, 2, 4)
    model.compile(optimizer = 'adam')
    model.fit(inputs, labels, epochs = 4)

``fit`` and ``evaluate`` take a last argument ``log`` (a bool, default ``True``): with ``log = False`` the call prints no START, FINISH
or TIMER lines and no progress bar, and returns the same statistics; ``log = False`` together with ``verbose = True`` raises ``ValueError``.

``Transformer.translate(source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None)`` encodes the source once and
then writes one token per step: each step runs ``decode`` on the start token and the tokens written so far, and takes the logits of
the last position. ``temperature = 0`` is greedy; otherwise it samples as ``GPT.generate`` does (one draw per step from the backend
generator, ``top_k`` keeps the ``k`` largest logits). It returns a numpy int64 array of the new tokens, without the start token.
There is no key and value cache. The choice of the next token (greedy, or sampled with ``top_k``) is one implementation in ``ztlearn.dl.models.choice``, used by both ``GPT`` and ``Transformer``. The example ``examples/text/seq2seq/seq2seq_transformer.py`` trains a
``Transformer`` to sort digits and prints the loss per token and the exact match of ``translate`` on held-out data; it is edited
to change the task or the model (its commented alternative lines show the reversed task and positions).

Padding. ``Transformer(..., layer_prefix = '', pad_token = None)`` takes sources and targets of different lengths in one batch when
they are padded on the right with ``pad_token`` (one id, inside both vocabularies). The source mask ``source != pad_token`` is built
inside the model: padded source positions are not attended to by the encoder or by the cross-attention of the decoder. The decoder's own
attention needs no padding mask (the causal mask already hides later positions). ``seq2seq_pairs(source, target, start_token, pad_token)``
gives the labels ``-1`` at the padded target positions, and ``compile`` then defaults to ``masked_sparse_categorical_crossentropy``
(``masked_scce``), which ignores the label ``-1``; ``compile(loss = None, ...)`` is the default. ``translate(..., end_token = None)``
takes an end token (not the pad token; the model needs a ``pad_token``): a row that has written it gets ``pad_token`` from then on, and no
further pass is run once every row has ended. The example ``seq2seq_transformer.py`` shows these arguments as commented alternative lines, to be uncommented by editing the file.

Layer by layer: context, Seq2Seq, generate and translate
--------------------------------------------------------

The models above build a transformer from sizes. A transformer can also be written one box of figure 1 of Vaswani et al., 2017 (arXiv 1706.03762)
per ``add`` line. A decoder-only model (GPT) is a plain ``Sequential`` of ``Embedding``, ``PositionalEncoding``, ``AddNorm`` boxes and
``Dense``. An encoder-decoder is two ``Sequential`` models: the decoder is built with ``context = encoder``, so its ``takes_context`` layers
(``AddNorm(CrossAttention(h))``, ``DecoderBlock``) are built for the pair of shapes (its own previous output, the encoder output), its ``forward`` takes
the pair ``[x, context]`` and its ``backward`` returns ``[grad_x, grad_context]``, the sum of the context gradients of those layers::

    encoder = Sequential(layer_prefix = 'encoder_')
    encoder.add(Embedding(source_vocab, 64, input_length = S))
    encoder.add(PositionalEncoding())
    encoder.add(AddNorm(MultiHeadAttention(4)))
    encoder.add(AddNorm(FeedForward(256)))

    decoder = Sequential(layer_prefix = 'decoder_', context = encoder)
    decoder.add(Embedding(target_vocab, 64, input_length = T))
    decoder.add(PositionalEncoding())
    decoder.add(AddNorm(MultiHeadAttention(4, causal = True)))
    decoder.add(AddNorm(CrossAttention(4)))
    decoder.add(AddNorm(FeedForward(256)))
    decoder.add(Dense(target_vocab))

    model = Seq2Seq(encoder, decoder)
    model.compile(optimizer = 'adam')
    model.fit(inputs, labels, batch_size = 32, epochs = 10)    # inputs, labels = seq2seq_pairs(source, target, start_token)
    tokens = translate(model, source, start_token)

``Seq2Seq(encoder, decoder)`` takes the same ``(N, S + t)`` token array as ``Transformer`` and has ``encode(source)``, ``decode(target, memory)``, ``forward``,
``compile`` (default loss ``sparse_categorical_crossentropy``), ``fit``, ``evaluate``, ``predict``, ``summary``, ``save_weights``, ``load_weights`` and the
``trainable`` setter over both models, with one optimizer; ``layers``, ``all_layers()`` and ``parameters()`` list the encoder first. The two models need
different ``layer_prefix`` values. Layers are added to the encoder or the decoder, never to the ``Seq2Seq`` (``add`` raises ``TypeError``).

``generate(model, tokens, max_new_tokens, temperature = 1.0, top_k = None, use_cache = False)`` extends a prompt with any decoder-only ``Sequential`` that maps tokens
``(N, L)`` to logits ``(N, L, V)`` (a ``GPT`` is one) and ``translate(model, source, start_token, max_new_tokens = None, temperature = 0.0, top_k = None)`` writes a
target with a ``Seq2Seq`` model. They are the functions form of ``GPT.generate`` and ``Transformer.translate``: the arguments, checks and token choice are the same
(``ztlearn.dl.models.choice`` and ``decisions``), and a model with the same layers and weights gives the same tokens. Padding is not available for layer-built models.
The examples ``examples/text/seq2seq/seq2seq_layers.py`` and ``examples/text/shakespeare/shakespeare_layers.py`` use them; each is a fixed model written out line by line, edited to change it, with commented alternative lines (``dropout``, ``TransformerBlock``, ``DecoderBlock``, ``Residual``).

ztlearn.dl.models.decisions module
----------------------------------

.. automodule:: ztlearn.dl.models.decisions
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.gpt module
----------------------------

.. automodule:: ztlearn.dl.models.gpt
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.choice module
-------------------------------

.. automodule:: ztlearn.dl.models.choice
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.sequential module
-----------------------------------

.. automodule:: ztlearn.dl.models.sequential
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.transformer module
------------------------------------

.. automodule:: ztlearn.dl.models.transformer
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.seq2seq module
--------------------------------

.. automodule:: ztlearn.dl.models.seq2seq
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.generation module
-----------------------------------

.. automodule:: ztlearn.dl.models.generation
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.dl.models.trainer module
--------------------------------

.. automodule:: ztlearn.dl.models.trainer
    :members:
    :undoc-members:
    :show-inheritance:


Module contents
---------------

.. automodule:: ztlearn.dl.models
    :members:
    :undoc-members:
    :show-inheritance:
