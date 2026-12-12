# -*- coding: utf-8 -*-
"""Model scenarios shared by the AC-15 (read-only run) and AC-17 (same numbers) tests and by
generate_recorded_numbers.py. Only the public interface of REFAC-002 is used (Sequential, layers,
register_opt, estimators), never anything from ztlearn.backend, so the same code runs on the tree
at commit cd5a1c6 and on the tree after this task."""

import numpy as np

from ztlearn.dl.models import Sequential
from ztlearn.dl.layers import (Dense, Conv2D, ConvLoop2D, Dropout, BatchNormalization, MaxPooling2D,
                               AveragePool2D, UpSampling2D, Flatten, Reshape, LayerNormalization1D,
                               Embedding, RNN, GRU, LSTM, Activation)
from ztlearn.optimizers import register_opt

OPTIMIZER_NAMES = ['sgd', 'sgd_momentum', 'nestrov', 'adam', 'adamax', 'adagrad', 'rmsprop', 'adadelta']


# ------------------------------------------------------------------ models and data

def cnn_model(size = 8):
    """ the digits CNN architecture of examples/digits/digits_cnn.py and benchmarks/cnn_batch.py """
    model = Sequential(init_method = 'he_uniform')
    model.add(Conv2D(filters = 32, kernel_size = (3, 3), activation = 'relu', input_shape = (1, size, size), padding = 'same'))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(Conv2D(filters = 64, kernel_size = (3, 3), activation = 'relu', padding = 'same'))
    model.add(MaxPooling2D(pool_size = (2, 2)))
    model.add(Dropout(0.25))
    model.add(BatchNormalization())
    model.add(Flatten())
    model.add(Dense(256, activation = 'relu'))
    model.add(Dropout(0.5))
    model.add(BatchNormalization())
    model.add(Dense(10, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.001))
    return model


def cnn_data(size = 8, n = 16, seed = 123):
    rng = np.random.RandomState(seed)
    return rng.rand(n, 1, size, size), np.eye(10)[rng.randint(0, 10, n)]


def gru_model():
    model = Sequential()
    model.add(GRU(3, input_shape = (4, 3)))
    model.add(Activation('softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'rmsprop', lr = 0.01))
    return model


def gru_data(n = 12, seed = 124):
    rng = np.random.RandomState(seed)
    return rng.rand(n, 4, 3), np.eye(3)[rng.randint(0, 3, (n, 4))]


def mlp_model():
    model = Sequential(init_method = 'he_normal')
    model.add(Dense(16, activation = 'relu', input_shape = (6,)))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy',
                  optimizer = register_opt(optimizer_name = 'sgd_momentum', lr = 0.05, momentum = 0.9))
    return model


def mlp_data(n = 20, seed = 125):
    rng = np.random.RandomState(seed)
    return rng.randn(n, 6), np.eye(3)[rng.randint(0, 3, n)]


# ------------------------------------------------------------------ result collection

def parameter_arrays(model, prefix):
    return {'{}/param/{}'.format(prefix, p.name): np.array(p.value, dtype = float) for p in model.parameters()}


def train_three_batches(model, x, y, prefix):
    """ three train_on_batch calls on one fixed batch; returns losses, accuracies, final parameters
    and the predictions after training, as a flat dict of float arrays """
    losses, accs = [], []
    for i in range(3):
        loss, acc = model.train_on_batch(x, y, epoch_num = i, batch_num = i + 1, batch_size = len(x))
        losses.append(float(loss))
        accs.append(float(acc))

    result = {'{}/loss'.format(prefix): np.array(losses), '{}/acc'.format(prefix): np.array(accs)}
    result.update(parameter_arrays(model, prefix))
    result['{}/predict'.format(prefix)] = np.array(model.predict(x), dtype = float)
    return result


def recorded_scenarios():
    """ AC-17: each scenario seeds numpy's global generator with 0, builds, and trains 3 batches """
    results = {}

    np.random.seed(0)
    model = cnn_model(8)
    x, y  = cnn_data(8)
    results.update(train_three_batches(model, x, y, 'cnn'))

    np.random.seed(0)
    model = gru_model()
    x, y  = gru_data()
    results.update(train_three_batches(model, x, y, 'gru'))

    np.random.seed(0)
    model = mlp_model()
    x, y  = mlp_data()
    results.update(train_three_batches(model, x, y, 'mlp'))

    return results


def split_arrays():
    """ AC-17: train_test_split(random_seed = 5) on fixed data """
    from ztlearn.utils import train_test_split
    x = np.arange(30, dtype = float).reshape(15, 2)
    y = np.arange(15)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_seed = 5)
    return {'split/x_train': np.array(x_train, dtype = float), 'split/x_test': np.array(x_test, dtype = float),
            'split/y_train': np.array(y_train), 'split/y_test': np.array(y_test)}


# ------------------------------------------------------------------ AC-15 scenarios (one fit epoch + predict)

def fit_and_collect(model, x, y, prefix, batch_size = 4):
    stats  = model.fit(x, y, batch_size = batch_size, epochs = 1)
    result = {'{}/train_loss'.format(prefix): np.array(stats['train_loss'], dtype = float),
              '{}/predict'.format(prefix): np.array(model.predict(x), dtype = float)}
    result.update(parameter_arrays(model, prefix))
    return result


def scenario_cnn():
    np.random.seed(7)
    x, y = cnn_data(8, 16)
    return fit_and_collect(cnn_model(8), x, y, 'cnn', batch_size = 8)


def make_embedding_model(recurrent_class):
    model = Sequential(init_method = 'he_uniform')
    model.add(Embedding(10, 4, input_length = 5))
    model.add(recurrent_class(6))
    model.add(Flatten())
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    return model


def scenario_embedding(recurrent_class):
    np.random.seed(7)
    rng = np.random.RandomState(31)
    x   = rng.randint(0, 10, (8, 5))
    y   = np.eye(3)[rng.randint(0, 3, 8)]
    return fit_and_collect(make_embedding_model(recurrent_class), x, y, recurrent_class.__name__.lower())


def scenario_embedding_rnn():
    return scenario_embedding(RNN)


def scenario_embedding_gru():
    return scenario_embedding(GRU)


def scenario_embedding_lstm():
    return scenario_embedding(LSTM)


def scenario_loop_pool_upsample():
    np.random.seed(7)
    rng   = np.random.RandomState(32)
    model = Sequential(init_method = 'he_uniform')
    model.add(ConvLoop2D(filters = 2, kernel_size = (3, 3), input_shape = (1, 6, 6), activation = 'relu'))
    model.add(AveragePool2D(pool_size = (2, 2), strides = (2, 2)))
    model.add(UpSampling2D(size = (2, 2)))
    model.add(Reshape((2 * 4 * 4,)))
    model.add(LayerNormalization1D())
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = 0.01))
    x = rng.rand(8, 1, 6, 6)
    y = np.eye(3)[rng.randint(0, 3, 8)]
    return fit_and_collect(model, x, y, 'loop_pool_upsample')


def scenario_estimators():
    from ztlearn.ml.regression import LinearRegression, LogisticRegression
    from ztlearn.ml.classification import Perceptron
    from ztlearn.ml.clustering import KMeans
    from ztlearn.ml.decomposition import PCA

    np.random.seed(7)
    rng = np.random.RandomState(33)
    opt = register_opt(optimizer_name = 'adam', lr = 0.05)
    x   = rng.randn(30, 3)
    yr  = x @ np.array([1.0, -2.0, 0.5]) + 0.3
    yc  = (x[:, 0] + x[:, 1] > 0).astype(float)

    result = {}

    linear = LinearRegression(epochs = 20, optimizer = opt, penalty_weight = 0)
    linear.fit(x, yr)
    result['linear/weights'] = np.array(linear.weights.value, dtype = float)
    result['linear/predict'] = np.array(linear.predict(x), dtype = float)

    logistic = LogisticRegression(epochs = 20, optimizer = opt)
    logistic.fit(x, yc)
    result['logistic/weights'] = np.array(logistic.weights.value, dtype = float)
    result['logistic/predict'] = np.array(logistic.predict(x), dtype = float)

    perceptron = Perceptron(epochs = 20, optimizer = opt)
    perceptron.fit(x, np.eye(2)[yc.astype(int)])
    result['perceptron/predict'] = np.array(perceptron.predict(x), dtype = float)

    kmeans = KMeans(n_clusters = 2, max_iter = 20)
    kmeans.fit(x)
    result['kmeans/centroids'] = np.array(kmeans.centroids, dtype = float)

    pca = PCA(n_components = 2)
    result['pca/fit_transform'] = np.array(pca.fit_transform(x), dtype = float)
    pca.fit(x)
    result['pca/transform'] = np.array(pca.transform, dtype = float)

    return result


def scenario_optimizer(name):
    np.random.seed(7)
    rng   = np.random.RandomState(34)
    model = Sequential(init_method = 'he_normal')
    model.add(Dense(8, activation = 'relu', input_shape = (4,)))
    model.add(Dense(3, activation = 'softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer = register_opt(optimizer_name = name, lr = 0.01))
    x = rng.randn(12, 4)
    y = np.eye(3)[rng.randint(0, 3, 12)]
    return fit_and_collect(model, x, y, 'opt_' + name, batch_size = 6)


READ_ONLY_SCENARIOS = {
    'a-digits-cnn'         : scenario_cnn,
    'b-embedding-rnn'      : scenario_embedding_rnn,
    'b-embedding-gru'      : scenario_embedding_gru,
    'b-embedding-lstm'     : scenario_embedding_lstm,
    'c-loop-pool-upsample' : scenario_loop_pool_upsample,
    'd-estimators'         : scenario_estimators,
}
for _name in OPTIMIZER_NAMES:
    READ_ONLY_SCENARIOS['opt-' + _name] = (lambda n = _name: scenario_optimizer(n))
