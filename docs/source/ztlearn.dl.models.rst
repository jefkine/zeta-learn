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

``GPT.generate(tokens, max_new_tokens, temperature = 1.0, top_k = None)`` extends a prompt one token at a time
and returns a numpy int64 array holding the prompt followed by the new tokens. With ``temperature = 0`` it is
greedy: each step takes the largest logit. With ``temperature > 0`` it samples from the softmax of the logits
divided by ``temperature``, using the backend generator (``B.seed``); ``top_k`` keeps only the ``k`` largest
logits. Once the sequence is longer than ``max_length`` the context window slides: each step reads the last
``max_length`` tokens. The two integer decisions of ``generate`` live in ``decisions.py``.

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

ztlearn.dl.models.sequential module
-----------------------------------

.. automodule:: ztlearn.dl.models.sequential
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
