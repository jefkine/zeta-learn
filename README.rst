zeta-learn
----------
zeta-learn is a minimalistic python machine learning library designed to deliver
fast and easy model prototyping.

zeta-learn aims to provide an extensive understanding of machine learning through
the use of straightforward algorithms and readily implemented examples making
it a useful resource for researchers and students.

 * **Documentation:** https://zeta-learn.com
 * **Python versions:** 3.5 and above
 * **Free software:** MIT license

Dependencies
------------
 - numpy >= 1.15.0
 - matplotlib >= 2.0.0
 - torch (optional, CPU only; ``pip install ztlearn[torch]``, then ``ZTLEARN_BACKEND=torch``)

Features
--------
 - Keras like Sequential API for building models.
 - Built on Numpy and Matplotlib.
 - Examples folder with readily implemented machine learning models.

Install
-------
  - pip install ztlearn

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

.. code:: python

  model = Sequential(init_method = 'he_uniform')
  model.add(Dense(64, activation = 'relu', input_shape = (8,)))
  model.add(Dense(3, activation = 'softmax'))
  model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.001))

  for p in model.parameters():
      print(p.name, p.value.shape)   # dense_1/weights (8, 64) ...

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
