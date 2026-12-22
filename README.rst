zeta-learn
----------
zeta-learn is a minimalistic python machine learning library designed to deliver
fast and easy model prototyping.

zeta-learn aims to provide an extensive understanding of machine learning through
the use of straightforward algorithms and readily implemented examples making
it a useful resource for researchers and students.

 * **Documentation:** https://zeta-learn.com
 * **Python versions:** 3.9 and above
 * **Free software:** MIT license

Dependencies
------------
 - numpy >= 1.15.0
 - matplotlib >= 2.0.0
 - scipy
 - pandas
 - torch (optional, CPU only; ``pip install ztlearn[torch]``, then ``ZTLEARN_BACKEND=torch``)

Features
--------
 - Keras like Sequential API for building models.
 - Built on Numpy and Matplotlib, with PyTorch (CPU) as an optional second backend.
 - Dense, convolution, pooling, recurrent (RNN, GRU, LSTM), normalisation, attention and transformer layers.
 - ``GPT`` and encoder-decoder ``Transformer`` models, ready-made or built layer by layer.
 - Gradients from hand-written backward passes or from automatic differentiation.
 - Classical estimators: linear, logistic, polynomial and elastic-net regression, KMeans, PCA, KNN and Perceptron.
 - Examples folder with readily implemented machine learning models.

Install
-------
The released version (2.2.0)::

    pip install ztlearn
    pip install ztlearn[torch]      # with the optional PyTorch backend

The current ``master``, from a clone of the repository::

    git clone https://github.com/jefkine/zeta-learn.git
    cd zeta-learn
    pip install -e .

``import ztlearn; print(ztlearn.__version__)`` prints the installed version, and ``CHANGELOG.md`` lists
what each release added.

Running the examples
--------------------
Run an example from inside its own directory, because the dataset loaders download and read
their files relative to it::

    cd examples/digits
    python digits_cnn.py

Each example trains a model, prints its summary and the loss per epoch, and shows its plots
(set ``MPLBACKEND=Agg`` in the environment to run without a display).

Choosing the backend and the differentiation mode
-------------------------------------------------
Both are chosen before a model is built, in the environment or in code::

    ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto python digits_cnn.py

.. code:: python

  from ztlearn import backend as B

  B.set_backend('torch')            # 'numpy' is the default
  B.set_differentiation('auto')     # 'manual' is the default

``fit``, ``predict`` and ``evaluate`` take numpy arrays on either backend. See ``docs/source/backend.rst``
and ``docs/source/differentiation.rst``.

Running the tests
-----------------
From a clone of the repository::

    pip install -e . pytest
    scripts/run-tests.sh

``scripts/run-tests.sh unit``, ``integration`` or ``regression`` runs one suite, and any
further arguments go to pytest (``scripts/run-tests.sh unit -k dense``). The integration
tests need PyTorch (``pip install ztlearn[torch]``) and are skipped without it.

Layers, parameters and optimizers (version 2.0)
-----------------------------------------------
Every trainable array is a ``Parameter`` (``value``, ``grad``, ``name``, ``trainable``).
A layer has four methods:

 - ``build(input_shape)`` stores the per-sample input shape and creates the layer's parameters.
 - ``forward(inputs, training)`` maps a batch to a batch.
 - ``backward(grad)`` sets ``grad`` on each parameter and returns the gradient for the previous layer.
   It never changes a parameter value and never calls an optimizer.
 - ``parameters()`` lists the layer's ``Parameter`` objects, e.g. ``dense.weights`` and ``dense.bias``.

Objectives use the mean convention: ``objective.backward`` is the gradient of the mean loss returned by
``objective.forward``. ``Sequential.train_on_batch`` runs forward, backward and one ``optimizer.step`` over
``model.parameters()``. Optimizer state is kept inside the optimizer, per parameter name, so
``model.compile`` builds the optimizer once. Layers added to a model are named
``<layer_prefix><class name>_<k>`` (``Sequential(layer_prefix = 'encoder_')``), which keeps parameter
names unique when models are stacked with ``layers.extend``. Arrays are ``float32`` by default
(``backend.set_floatx('float64')`` changes it). Initializers and dropout draw from the backend's own
generator: call ``backend.seed(n)`` for repeatable runs; ``np.random.seed`` has no effect on them.
``model.fit`` and ``model.evaluate`` print a START, FINISH and TIMER log and a progress bar; ``log = False``
makes the call print nothing.

.. code:: python

  model = Sequential(init_method = 'he_uniform')
  model.add(Dense(64, activation = 'relu', input_shape = (8,)))
  model.add(Dense(3, activation = 'softmax'))
  model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.001))

  for p in model.parameters():
      print(p.name, p.value.shape)   # dense_1/weights (8, 64) ...

Transformer models (version 2.1)
--------------------------------
Version 2.1 adds attention and transformer layers (``MultiHeadAttention``, ``TransformerBlock``) and two
models built from them. ``GPT`` is a decoder-only language model on integer tokens; ``generate`` extends a prompt
one token at a time (``temperature = 0`` is greedy). ``Transformer`` is an encoder-decoder: its input is the source
tokens followed by the decoder input tokens, ``seq2seq_pairs`` builds that input and the labels, and ``translate``
writes the target for a source. Both output logits and compile with ``sparse_categorical_crossentropy`` by default.

.. code-block:: python

  from ztlearn import backend as B
  from ztlearn.dl.models import GPT
  from ztlearn.optimizers import register_opt
  from ztlearn.utils import next_token_pairs

  B.seed(1)
  tokens = [i % 5 for i in range(200)]               # the repeating sequence 0 1 2 3 4 0 1 ...
  x, y   = next_token_pairs(tokens, 8)

  model = GPT(5, 8, 16, 1, 2)                        # vocab_size, max_length, embedding_dim, num_layers, num_heads
  model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
  model.fit(x, y, batch_size = 32, epochs = 5)

  print(model.generate([0, 1, 2], max_new_tokens = 5, temperature = 0))

.. code-block:: python

  import numpy as np

  from ztlearn import backend as B
  from ztlearn.dl.models import Transformer
  from ztlearn.optimizers import register_opt
  from ztlearn.utils import seq2seq_pairs

  B.seed(1)
  START  = 10                                        # the decoder's first input token
  source = np.random.RandomState(1).randint(0, 10, (200, 4))
  target = np.sort(source, axis = 1)                 # the task: sort the digits

  x, y   = seq2seq_pairs(source, target, START)

  model = Transformer(10, 11, 4, 4, 16, 1, 2)        # source_vocab, target_vocab, source_length, target_length,
  model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))  # embedding_dim, num_layers, num_heads
  model.fit(x, y, batch_size = 32, epochs = 5)

  print(model.translate(source[:2], START))

The examples ``examples/text/shakespeare/shakespeare_gpt.py`` and ``examples/text/seq2seq/seq2seq_transformer.py``
train larger versions of these two models, and ``seq2seq_layers.py`` and ``shakespeare_layers.py`` in the same directories build them layer by layer. The examples take no command-line options: each file holds a fixed model, so edit the file to change a set-up, and uncomment one of its commented alternative lines. See ``CHANGELOG.md`` for everything added in 2.1 and 2.2.

Padding masks and quiet training (version 2.2)
----------------------------------------------
Version 2.2 lets the encoder-decoder models train on sources of different lengths. Shorter sequences are
padded on the right with one extra token: ``Transformer(..., pad_token = id)`` masks that token in the attention
and compiles with ``masked_sparse_categorical_crossentropy``, which ignores the label ``-1`` that
``seq2seq_pairs(..., pad_token = id)`` gives to padded target positions. ``translate(..., end_token = id)`` stops a
row at its end token. ``fit`` and ``evaluate`` take ``log = False`` to print nothing. ``ztlearn.__version__`` is
now the version string.

.. code-block:: python

  import numpy as np

  from ztlearn import backend as B
  from ztlearn.dl.models import Transformer
  from ztlearn.optimizers import register_opt
  from ztlearn.utils import seq2seq_pairs

  B.seed(1)
  START, PAD = 11, 10                                # the decoder's first input token and the padding token
  source = np.random.RandomState(1).randint(0, 10, (200, 4))
  source[:100, 3] = PAD                              # half of the sources have three digits, padded on the right
  target = np.sort(source, axis = 1)                 # PAD is the largest id, so it stays on the right

  x, y   = seq2seq_pairs(source, target, START, pad_token = PAD)   # label -1 at the padded target positions

  model = Transformer(11, 12, 4, 4, 16, 1, 2, pad_token = PAD)     # the mask and the masked loss are set up inside
  model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
  model.fit(x, y, batch_size = 32, epochs = 5, log = False)        # log = False: no progress output

  print(model.translate(source[:2], START))

Models built layer by layer (on master, after 2.2)
--------------------------------------------------
Not yet in a release: a transformer can be written with one ``add`` line for each box of figure 1 of
"Attention Is All You Need". ``AddNorm(layer)`` is the "Add & Norm" box around a layer,
``Sequential(..., context = encoder)`` is a model that reads the output of another model,
``Seq2Seq(encoder, decoder)`` joins the two, and the functions ``generate`` and ``translate`` of
``ztlearn.dl.models`` write text with such models.

.. code-block:: python

  from ztlearn import backend as B
  from ztlearn.dl.models import Sequential, generate
  from ztlearn.dl.layers import AddNorm, MultiHeadAttention, FeedForward
  from ztlearn.dl.layers import Dense, Embedding, PositionalEmbedding
  from ztlearn.optimizers import register_opt
  from ztlearn.utils import next_token_pairs

  B.seed(1)
  tokens = [i % 5 for i in range(200)]               # the repeating sequence 0 1 2 3 4 0 1 ...
  x, y   = next_token_pairs(tokens, 8)

  model = Sequential(init_method = 'glorot_uniform')
  model.add(Embedding(5, 16, input_length = 8))                    # embedding
  model.add(PositionalEmbedding(8))                                # learned positions
  model.add(AddNorm(MultiHeadAttention(2, causal = True)))         # masked multi-head attention, add & norm
  model.add(AddNorm(FeedForward(32)))                              # feed forward, add & norm
  model.add(Dense(5))                                              # linear (the softmax is in the loss)
  model.compile(loss = 'sparse_categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
  model.fit(x, y, batch_size = 32, epochs = 5, log = False)

  print(generate(model, [0, 1, 2], 5, temperature = 0))            # [0 1 2 3 4 0 1 2]

Benchmarks
----------

``benchmarks/cnn_batch.py`` times one training batch of the digits CNN and ``benchmarks/rnn_batch.py`` times one
training batch of an ``RNN``, ``GRU`` or ``LSTM`` model. Both take ``--backend``, ``--diff``, ``--floatx`` and
``--json``. The thread count of the array libraries changes the timings; see ``docs/source/backend.rst``
(``OMP_NUM_THREADS``).

Automatic differentiation
-------------------------

Gradients come from each layer's hand-written ``backward`` (``manual``, the default) or from a
reverse-mode tape over the forward pass (``auto``). Choose with ``ZTLEARN_DIFF=auto`` in the
environment or ``backend.set_differentiation('auto')`` before building a model. In ``auto`` mode
a custom layer needs only ``build``, ``forward`` and ``parameters``; in ``manual`` mode it
raises ``NotImplementedError`` when trained. Each mode has an engine in ``ztlearn.differentiation``
(``ManualEngine``, ``TapeEngine``) that the trainer calls through ``get_engine()``. ``RNN`` applies
``bptt_truncate`` in ``manual`` mode only; ``auto`` mode gives the full gradient. See
``docs/source/differentiation.rst``.

Saving and loading (version 2.0)
--------------------------------
``model.save_weights(path)`` writes the parameters and the layer buffers (such as the running statistics of
``BatchNormalization``) to one ``.npz`` file; ``model.load_weights(path)`` reads it into a model of the same
architecture and raises ``ValueError``, changing nothing, when names or shapes differ. With
``optimizer = True`` on both calls the optimizer state is saved and restored too
(``optimizer.state_dict()`` and ``optimizer.load_state_dict(state)``), so training can be continued. Files
are plain arrays, read with ``allow_pickle = False``.

Examples
--------

Principal Component Analysis (PCA)
##################################

`DIGITS Dataset - PCA <https://github.com/jefkine/zeta-learn/blob/master/examples/digits/digits_pca.py>`_
=====================
.. image:: /examples/plots/results/pca/digits_pca.png
      :align: center
      :alt: digits pca


`MNIST Dataset - PCA <https://github.com/jefkine/zeta-learn/blob/master/examples/mnist/mnist_pca.py>`_
====================
.. image:: /examples/plots/results/pca/mnist_pca.png
      :align: center
      :alt: mnist pca

KMEANS
######

`K-Means Clustering (4 Clusters) <https://github.com/jefkine/zeta-learn/blob/master/examples/clusters/kmeans_cluestering.py>`_
================================
.. image:: /examples/plots/results/kmeans/k_means_4_clusters.png
      :align: center
      :alt: k-means (4 clusters)

Convolutional Neural Network (CNN)
##################################


`DIGITS Dataset Model Summary <https://github.com/jefkine/zeta-learn/blob/master/examples/digits/digits_cnn.py>`_
=============================
.. code:: html

  DIGITS CNN

  Input Shape: (1, 8, 8)
  +---------------------+---------+--------------+
  ¦ LAYER TYPE          ¦  PARAMS ¦ OUTPUT SHAPE ¦
  +---------------------+---------+--------------+
  ¦ Conv2D              ¦     320 ¦   (32, 8, 8) ¦
  ¦ Activation: RELU    ¦       0 ¦   (32, 8, 8) ¦
  ¦ Dropout             ¦       0 ¦   (32, 8, 8) ¦
  ¦ BatchNormalization  ¦      64 ¦   (32, 8, 8) ¦
  ¦ Conv2D              ¦  18,496 ¦   (64, 8, 8) ¦
  ¦ Activation: RELU    ¦       0 ¦   (64, 8, 8) ¦
  ¦ MaxPooling2D        ¦       0 ¦   (64, 7, 7) ¦
  ¦ Dropout             ¦       0 ¦   (64, 7, 7) ¦
  ¦ BatchNormalization  ¦     128 ¦   (64, 7, 7) ¦
  ¦ Flatten             ¦       0 ¦     (3,136,) ¦
  ¦ Dense               ¦ 803,072 ¦       (256,) ¦
  ¦ Activation: RELU    ¦       0 ¦       (256,) ¦
  ¦ Dropout             ¦       0 ¦       (256,) ¦
  ¦ BatchNormalization  ¦     512 ¦       (256,) ¦
  ¦ Dense               ¦   2,570 ¦        (10,) ¦
  +---------------------+---------+--------------+

  TOTAL PARAMETERS: 825,162

DIGITS Dataset Model Results
============================
.. image:: /examples/plots/results/cnn/digits_cnn_tiled_results.png
      :align: center
      :alt: digits cnn results tiled

DIGITS Dataset Model Loss
=========================
.. image:: /examples/plots/results/cnn/digits_cnn_loss_graph.png
      :align: center
      :alt: digits model loss

DIGITS Dataset Model Accuracy
=============================
.. image:: /examples/plots/results/cnn/digits_cnn_accuracy_graph.png
      :align: center
      :alt: digits model accuracy

`MNIST Dataset Model Summary <https://github.com/jefkine/zeta-learn/blob/master/examples/mnist/mnist_cnn.py>`_
============================
.. code:: html

  MNIST CNN

  Input Shape: (1, 28, 28)
  +---------------------+------------+--------------+
  ¦ LAYER TYPE          ¦     PARAMS ¦ OUTPUT SHAPE ¦
  +---------------------+------------+--------------+
  ¦ Conv2D              ¦        320 ¦ (32, 28, 28) ¦
  ¦ Activation: RELU    ¦          0 ¦ (32, 28, 28) ¦
  ¦ Dropout             ¦          0 ¦ (32, 28, 28) ¦
  ¦ BatchNormalization  ¦         64 ¦ (32, 28, 28) ¦
  ¦ Conv2D              ¦     18,496 ¦ (64, 28, 28) ¦
  ¦ Activation: RELU    ¦          0 ¦ (64, 28, 28) ¦
  ¦ MaxPooling2D        ¦          0 ¦ (64, 27, 27) ¦
  ¦ Dropout             ¦          0 ¦ (64, 27, 27) ¦
  ¦ BatchNormalization  ¦        128 ¦ (64, 27, 27) ¦
  ¦ Flatten             ¦          0 ¦    (46,656,) ¦
  ¦ Dense               ¦ 11,944,192 ¦       (256,) ¦
  ¦ Activation: RELU    ¦          0 ¦       (256,) ¦
  ¦ Dropout             ¦          0 ¦       (256,) ¦
  ¦ BatchNormalization  ¦        512 ¦       (256,) ¦
  ¦ Dense               ¦      2,570 ¦        (10,) ¦
  +---------------------+------------+--------------+

  TOTAL PARAMETERS: 11,966,282

MNIST Dataset Model Results
===========================
.. image:: /examples/plots/results/cnn/mnist_cnn_tiled_results.png
      :align: center
      :alt: mnist cnn results tiled


Regression
##########

`Linear Regression <https://github.com/jefkine/zeta-learn/blob/master/examples/boston/boston_linear_regression.py>`_
==================
.. image:: /examples/plots/results/regression/linear_regression.png
      :align: center
      :alt: linear regression

`Polynomial Regression <https://github.com/jefkine/zeta-learn/blob/master/examples/boston/boston_polynomial_regression.py>`_
======================
.. image:: /examples/plots/results/regression/polynomial_regression.png
      :align: center
      :alt: polynomial regression

`Elastic Regression <https://github.com/jefkine/zeta-learn/blob/master/examples/boston/boston_elastic_regression.py>`_
=================
.. image:: /examples/plots/results/regression/elastic_regression.png
      :align: center
      :alt: elastic regression
