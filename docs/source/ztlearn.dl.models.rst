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
