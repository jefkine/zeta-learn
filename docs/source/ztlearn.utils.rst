ztlearn.utils package
=====================

Submodules
----------

Tokenizer
---------

``CharTokenizer(text)`` maps each distinct character of a text to an integer id: ``encode`` turns text into a
list of ids and ``decode`` turns a list, numpy array or backend array of ids back into text. ``next_token_pairs(tokens,
length, step = 1)`` cuts a token sequence into windows ``x`` and the same windows shifted by one token ``y``,
the training pairs of a language model such as ``GPT``.

``perplexity(loss, length = 1)`` turns a loss into perplexity, ``exp(loss / length)``. The objective of a language model
(``sparse_categorical_crossentropy``) gives a loss that is a sum over the tokens of a sequence, so ``fit`` reports a number
that grows with the sequence length. Dividing it by the sequence length ``length`` gives the loss per token, and the
exponential of the loss per token is the perplexity: a perplexity of ``k`` is the uncertainty of a fair choice among ``k``
characters (``1`` is a certain guess, the vocabulary size is a blind one). ``loss`` may be one number or a list of numbers,
as in the statistics returned by ``fit``.

``seq2seq_pairs(source, target, start_token)`` prepares the training data of ``Transformer``. ``source`` ``(N, S)`` and ``target``
``(N, T)`` are integer arrays; it returns ``inputs`` ``(N, S + T)``, with ``inputs[i] = source[i] ++ [start_token] ++ target[i, :T - 1]``
(the target shifted right by one, teacher forcing), and ``labels`` equal to ``target``, both numpy int64 arrays. With ``pad_token`` (the id that pads the sequences on the right)
``labels`` has ``-1`` wherever the target is the pad token, the label that ``masked_sparse_categorical_crossentropy`` ignores; a target row
with a real token after a pad token, and ``start_token`` equal to ``pad_token``, raise ``ValueError``.

The example ``examples/text/seq2seq/seq2seq_transformer.py`` trains a ``Transformer`` on a generated task (``--task sort``,
``reverse`` or ``add``; ``add`` needs many more epochs) and prints, per epoch, the loss per token and the exact match of
``translate`` on held-out sequences. Run it from its own directory (``--help`` lists the options)::

    cd examples/text/seq2seq
    ../../../.venv/bin/python seq2seq_transformer.py --task reverse

The example ``examples/text/shakespeare/shakespeare_gpt.py`` trains a character-level ``GPT`` on the Shakespeare text of
``ztlearn/datasets/text/``, prints the loss per token and the validation perplexity after each epoch, and prints generated
text. Run it from its own directory, with options such as ``--epochs`` or ``--length`` (``--help`` lists them)::

    cd examples/text/shakespeare
    ../../../.venv/bin/python shakespeare_gpt.py --epochs 5 --generate 300

The options ``--experts`` and ``--expert-top-k`` build the blocks with a mixture of experts (``GPT`` arguments
``num_experts`` and ``expert_top_k``): ``--experts 4`` gives each block four experts, and ``--expert-top-k 2`` keeps the two
best-scored experts per position. The default ``0`` of both means plain blocks and all experts. ``--expert-top-k`` needs
``--experts`` above 0 and is at most ``--experts``::

    ../../../.venv/bin/python shakespeare_gpt.py --experts 4 --expert-top-k 2

The flag ``--tie-weights`` (no value) sets the ``GPT`` argument ``tie_weights``: the output layer is a ``TiedDense`` that
reuses the embedding matrix, so the model has fewer parameters::

    ../../../.venv/bin/python shakespeare_gpt.py --tie-weights

The option ``--positional {learned,sinusoidal,rotary}`` (default ``learned``) sets the ``GPT`` argument ``positional``;
``rotary`` rotates the query and key inside each attention layer instead of adding position vectors::

    ../../../.venv/bin/python shakespeare_gpt.py --positional rotary

ztlearn.utils.conv\_utils module
--------------------------------

.. automodule:: ztlearn.utils.conv_utils
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.data\_utils module
--------------------------------

.. automodule:: ztlearn.utils.data_utils
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.im2col\_utils module
----------------------------------

.. automodule:: ztlearn.utils.im2col_utils
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.plot\_utils module
--------------------------------

.. automodule:: ztlearn.utils.plot_utils
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.sequence\_utils module
------------------------------------

.. automodule:: ztlearn.utils.sequence_utils
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.text\_utils module
--------------------------------

.. automodule:: ztlearn.utils.text_utils
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.tokenizer module
------------------------------

.. automodule:: ztlearn.utils.tokenizer
    :members:
    :undoc-members:
    :show-inheritance:

ztlearn.utils.time\_deco\_utils module
--------------------------------------

.. automodule:: ztlearn.utils.time_deco_utils
    :members:
    :undoc-members:
    :show-inheritance:


Module contents
---------------

.. automodule:: ztlearn.utils
    :members:
    :undoc-members:
    :show-inheritance:
