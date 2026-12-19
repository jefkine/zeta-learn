# -*- coding: utf-8 -*-

import math as mt

from ztlearn import backend as B


def _sample_axes(predictions):
    """ every axis but the first: the loss of a sample sums over them and the mean is over the samples """
    return tuple(range(1, B.ndim(predictions)))


class Objective(object):

    def clip_predictions(self, predictions, epsilon = 1e-15):
        clipped_predictions = B.clip(predictions, epsilon, 1 - epsilon)
        clipped_divisor     = B.maximum(B.multiply(predictions, 1 - predictions), epsilon)

        return clipped_predictions, clipped_divisor

    clip = clip_predictions # the name used up to version 2.0.0

    def error(self, predictions, targets):
        error     = targets - predictions
        abs_error = B.abs(error)

        return error, abs_error

    def add_fuzz_factor(self, np_array, epsilon = 1e-05):
        return B.add(np_array, epsilon)

    @property
    def objective_name(self):
        return self.__class__.__name__


class MeanSquaredError:

    """
    **Mean Squared error (MSE)**

    MSE measures  the average squared difference between the predictions and the
    targets. The closer  the predictions are to  the targets  the more efficient
    the estimator.

    References:
        [1] Mean Squared error
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Mean_squared_error
    """

    def loss(self, predictions, targets, np_type):

        """
        Applies the MeanSquaredError Loss to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of MeanSquaredError Loss to prediction and targets
        """

        return 0.5 * B.mean(B.sum(B.square(predictions - targets), axis = _sample_axes(predictions)))

    def derivative(self, predictions, targets, np_type):

        """
        Applies the MeanSquaredError Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of MeanSquaredError Derivative to prediction and targets
        """

        return B.divide(predictions - targets, predictions.shape[0])

    def accuracy(self, predictions, targets, threshold = 0.5):
        return 0

    @property
    def objective_name(self):
        return self.__class__.__name__


class HellingerDistance:

    """
    **Hellinger Distance**

    Hellinger Distance is used to quantify the similarity between two probability
    distributions.

    References:
        [1] Hellinger Distance
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Hellinger_distance
    """

    SQRT_2 = mt.sqrt(2)

    def sqrt_difference(self, predictions, targets):
        return B.sqrt(predictions) - B.sqrt(targets)

    def loss(self, predictions, targets, np_type):

        """
        Applies the HellingerDistance Loss to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of HellingerDistance Loss to prediction and targets
        """

        root_difference = self.sqrt_difference(predictions, targets)

        return B.mean(B.divide(B.sum(B.square(root_difference), axis = _sample_axes(predictions)), HellingerDistance.SQRT_2))

    def derivative(self, predictions, targets, np_type):

        """
        Applies the HellingerDistance Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of HellingerDistance Derivative to prediction and targets
        """

        root_difference = self.sqrt_difference(predictions, targets)

        return B.divide(root_difference,
                              predictions.shape[0] * B.multiply(HellingerDistance.SQRT_2, B.sqrt(predictions)))


    def accuracy(self, predictions, targets, threshold = 0.5):
        return 0

    @property
    def objective_name(self):
        return self.__class__.__name__


class HingeLoss:

    """
    **Hinge Loss**

    Hinge Loss  also known  as  SVM Loss is used "maximum-margin" classification,
    most notably for support vector machines (SVMs)

    References:
        [1] Hinge loss
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Hinge_loss
    """

    def loss(self, predictions, targets, np_type):

        """
        Applies the Hinge-Loss to Loss prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of Hinge-Loss Loss to prediction and targets
        """

        correct_class = predictions[B.arange(predictions.shape[0]), B.argmax(targets, axis = 1)]
        margins       = B.maximum(0, predictions - correct_class[:, None] + 1.0) # delta = 1.0

        margins = B.index_update(margins, (B.arange(predictions.shape[0]), B.argmax(targets, axis = 1)), 0)

        return B.mean(B.sum(margins, axis = 1))

    def derivative(self, predictions, targets, np_type):

        """
        Applies the Hinge-Loss Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of Hinge-Loss Derivative to prediction and targets
        """

        correct_class = predictions[B.arange(predictions.shape[0]), B.argmax(targets, axis = 1)]
        binary        = B.maximum(0, predictions - correct_class[:, None] + 1.0) # delta = 1.0

        binary          = B.where(binary > 0, 1.0, binary)
        class_index     = (B.arange(predictions.shape[0]), B.argmax(targets, axis = 1))
        binary          = B.index_update(binary, class_index, 0) # the correct class is not a margin
        incorrect_class = B.sum(binary, axis = 1)

        binary = B.index_update(binary, class_index, -incorrect_class)

        return B.divide(binary, predictions.shape[0])

    def accuracy(self, predictions, targets, threshold = 0.5):

        """
        Calculates the Hinge-Loss Accuracy Score given prediction and targets

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.float32: the output of Hinge-Loss Accuracy Score
        """

        return B.mean(B.argmax(predictions, axis = 1) == B.argmax(targets, axis = 1))

    @property
    def objective_name(self):
        return self.__class__.__name__


class BinaryCrossEntropy(Objective):

    """
    **Binary Cross Entropy**

    Binary CrossEntropy measures the performance of a classification model whose
    output is a probability value between 0 & 1. 'Binary' is meant for  discrete
    classification  tasks in which  the classes are independent and not mutually
    exclusive. Targets here could be either 0 or 1 scalar

    References:
        [1] Cross Entropy
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Cross_entropy
    """

    def loss(self, predictions, targets, np_type):

        """
        Applies the BinaryCrossEntropy Loss to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of BinaryCrossEntropy Loss to prediction and targets
        """

        clipped_predictions, _ = super(BinaryCrossEntropy, self).clip_predictions(predictions)

        return  B.mean(
                    -B.sum(
                        B.multiply(targets, B.log(clipped_predictions)) +
                        B.multiply((1 - targets), B.log(1 - clipped_predictions)),
                        axis = _sample_axes(predictions)
                    )
                )

    def derivative(self, predictions, targets, np_type):

        """
        Applies the BinaryCrossEntropy Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of BinaryCrossEntropy Derivative to prediction and targets
        """

        clipped_predictions, clipped_divisor = super(BinaryCrossEntropy, self).clip_predictions(predictions)

        return B.divide((clipped_predictions - targets), predictions.shape[0] * clipped_divisor)

    def accuracy(self, predictions, targets, threshold = 0.5):

        """
        Calculates the BinaryCrossEntropy Accuracy Score given prediction and targets

        Args:
            predictions (numpy.array)  : the predictions numpy array
            targets     (numpy.array)  : the targets numpy array
            threshold   (numpy.float32): the threshold value

        Returns:
            numpy.float32: the output of BinaryCrossEntropy Accuracy Score
        """

        return 1 - B.divide(B.count_nonzero((predictions > threshold) == targets), float(B.size(targets)))

    @property
    def objective_name(self):
        return self.__class__.__name__


class CategoricalCrossEntropy(Objective):

    """
    **Categorical Cross Entropy**

    Categorical Cross Entropy measures the performance of a classification model
    whose  output  is a  probability  value  between  0 and 1.  'Categorical' is
    meant for discrete  classification tasks  in which  the classes are mutually
    exclusive.

    References:
        [1] Cross Entropy
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Cross_entropy
    """

    def loss(self, predictions, targets, np_type):

        """
        Applies the CategoricalCrossEntropy Loss to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of CategoricalCrossEntropy Loss to prediction and targets
        """

        clipped_predictions, _ = super(CategoricalCrossEntropy, self).clip_predictions(predictions)

        # the sum is over every axis but the batch: the mean over the batch then matches derivative, which divides by the batch size
        return B.mean(-B.sum(B.multiply(targets, B.log(clipped_predictions)), axis = _sample_axes(predictions)))

    def derivative(self, predictions, targets, np_type):

        """
        Applies the CategoricalCrossEntropy Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of CategoricalCrossEntropy Derivative to prediction and targets
        """

        clipped_predictions, _ = super(CategoricalCrossEntropy, self).clip_predictions(predictions)

        return B.divide(-targets, predictions.shape[0] * clipped_predictions)

    def accuracy(self, predictions, targets):

        """
        Calculates the CategoricalCrossEntropy Accuracy Score given prediction and targets

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.float32: the output of CategoricalCrossEntropy Accuracy Score
        """

        return B.mean(B.argmax(predictions, axis = 1) == B.argmax(targets, axis = 1))

    @property
    def objective_name(self):
        return self.__class__.__name__


class KLDivergence(Objective):

    """
    **KL Divergence**

     Kullback–Leibler  divergence (also called relative entropy) is a measure of
     divergence between two probability distributions.

    """

    def loss(self, predictions, targets, np_type):

        """
        Applies the KLDivergence Loss to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of KLDivergence Loss to prediction and targets
        """

        targets     = super(KLDivergence, self).add_fuzz_factor(targets)
        predictions = super(KLDivergence, self).add_fuzz_factor(predictions)

        return B.mean(B.sum(B.multiply(targets, B.log(B.divide(targets, predictions))), axis = _sample_axes(predictions)))

    def derivative(self, predictions, targets, np_type):

        """
        Applies the KLDivergence Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of KLDivergence Derivative to prediction and targets
        """

        targets     = super(KLDivergence, self).add_fuzz_factor(targets)
        predictions = super(KLDivergence, self).add_fuzz_factor(predictions)

        return B.divide(-B.divide(targets, predictions), predictions.shape[0])

    def accuracy(self, predictions, targets):

        """
        Calculates the KLDivergence Accuracy Score given prediction and targets

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.float32: the output of KLDivergence Accuracy Score
        """

        return B.mean(B.argmax(predictions, axis = 1) == B.argmax(targets, axis = 1))

    @property
    def objective_name(self):
        return self.__class__.__name__


class HuberLoss(Objective):

    """
    **Huber Loss**

     Huber Loss: is a loss function  used in robust regression where it is found
     to be less sensitive to outliers in data than the squared error loss.

     References:
         [1] Huber Loss
             * [Wikipedia Article] https://en.wikipedia.org/wiki/Huber_loss

         [2] Huber loss
             * [Wikivisually Article] https://wikivisually.com/wiki/Huber_loss

    """

    def loss(self, predictions, targets, np_type, delta = 1.):

        """
        Applies the HuberLoss Loss to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of KLDivergence Loss to prediction and targets
        """

        error, abs_error = super(HuberLoss, self).error(predictions, targets)

        return B.mean(B.sum(B.where(abs_error < delta,
                                                          0.5 * (B.square(error)),
                                                          delta * abs_error - 0.5 * (mt.pow(delta, 2))), axis = _sample_axes(predictions)))

    def derivative(self, predictions, targets, np_type, delta = 1.):

        """
        Applies the HuberLoss Derivative to prediction and targets provided

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.array: the output of KLDivergence Derivative to prediction and targets
        """

        error, abs_error = super(HuberLoss, self).error(predictions, targets)

        return B.divide(B.where(abs_error < delta, -error, -delta * B.sign(error)), predictions.shape[0])

    def accuracy(self, predictions, targets):

        """
        Calculates the HuberLoss Accuracy Score given prediction and targets

        Args:
            predictions (numpy.array): the predictions numpy array
            targets     (numpy.array): the targets numpy array

        Returns:
            numpy.float32: the output of KLDivergence Accuracy Score
        """

        return B.mean(predictions - targets)

    @property
    def objective_name(self):
        return self.__class__.__name__


class SparseCategoricalCrossEntropy(Objective):

    """
    **Sparse Categorical Cross Entropy**

    Sparse Categorical Cross Entropy is the cross entropy between the softmax of
    the  logits  and  integer class labels.  The  inputs  are  LOGITS,  the raw
    outputs  of the last layer,  so the model must  not end in a softmax  layer
    (use for example Dense(C) with no activation; predict then returns logits).
    The labels are whole numbers in [0, C), one per position,  so no one-hot
    array is needed.

    With z the logits of shape (N, C) or (N, T, C), y the labels of shape (N,)
    or (N, T), and m the row maximum of z over the last axis:

        log p       = (z - m) - log(sum(exp(z - m)))   over the last axis
        loss        = mean over the batch of the sum over the other axes of -log p[..., y]
                    = -1/N * sum log p[n, y_n]            for (N, C) logits
                    = -1/N * sum log p[n, t, y_nt]        for (N, T, C) logits
        d loss / dz = (softmax(z) - onehot(y)) / N
        accuracy    = mean over all positions of (argmax(z) == y)

    Reduction: the sum is over every axis but the batch and the mean is over the
    batch,  as in the other objectives.  For (N, T, C) logits the loss is the
    mean over sequences of the summed token losses, which is T times the
    per-token mean.  A label below 0 or at or above C raises IndexError, labels
    of the wrong shape and logits that are not 2-D or 3-D raise ValueError.

    References:
        [1] Cross Entropy
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Cross_entropy
        [2] LogSumExp
            * [Wikipedia Article] https://en.wikipedia.org/wiki/LogSumExp
    """

    label_dtype = 'int64' # the dtype of the labels that Trainer passes in

    def prepare_labels(self, predictions, targets):

        """ checks the logits and labels and returns the labels as an int64 array """

        if B.ndim(predictions) not in (2, 3):
            raise ValueError('logits must be 2-D (N, C) or 3-D (N, T, C), got {} dimension(s)'.format(B.ndim(predictions)))

        labels = B.asarray(targets, dtype = SparseCategoricalCrossEntropy.label_dtype)

        if B.shape(labels) != B.shape(predictions)[:-1]:
            raise ValueError('labels must have shape {} for logits of shape {}, got {}'.format(B.shape(predictions)[:-1],
                                                                                               B.shape(predictions),
                                                                                               B.shape(labels)))

        if bool(B.any(labels < 0)) or bool(B.any(labels >= B.shape(predictions)[-1])):
            raise IndexError('labels must be in [0, {})'.format(B.shape(predictions)[-1]))

        return labels

    def loss(self, predictions, targets, np_type):

        """
        Applies the SparseCategoricalCrossEntropy Loss to logits and integer labels provided

        Args:
            predictions (numpy.array): the logits, shape (N, C) or (N, T, C)
            targets     (numpy.array): the integer labels, shape (N,) or (N, T)

        Returns:
            numpy.array: the output of SparseCategoricalCrossEntropy Loss to logits and labels
        """

        labels = self.prepare_labels(predictions, targets)

        # the row maximum is taken out for safety: it is detached, so it does not change the gradient
        shifted   = predictions - B.max(B.detach(predictions), axis = -1, keepdims = True)
        log_probs = shifted - B.log(B.sum(B.exp(shifted), axis = -1, keepdims = True))
        picked    = B.squeeze(B.take_along_axis(log_probs, B.expand_dims(labels, -1), axis = -1), axis = -1)

        return B.divide(-B.sum(picked), B.shape(predictions)[0])

    def derivative(self, predictions, targets, np_type):

        """
        Applies the SparseCategoricalCrossEntropy Derivative to logits and integer labels provided

        Args:
            predictions (numpy.array): the logits, shape (N, C) or (N, T, C)
            targets     (numpy.array): the integer labels, shape (N,) or (N, T)

        Returns:
            numpy.array: the output of SparseCategoricalCrossEntropy Derivative: (softmax - onehot) / N
        """

        labels = self.prepare_labels(predictions, targets)

        exponents = B.exp(predictions - B.max(predictions, axis = -1, keepdims = True))
        softmax   = B.divide(exponents, B.sum(exponents, axis = -1, keepdims = True))
        one_hot   = B.astype(B.expand_dims(labels, -1) == B.arange(B.shape(predictions)[-1]), B.dtype(predictions))

        return B.divide(softmax - one_hot, B.shape(predictions)[0])

    def accuracy(self, predictions, targets):

        """
        Calculates the SparseCategoricalCrossEntropy Accuracy Score given logits and labels

        Args:
            predictions (numpy.array): the logits, shape (N, C) or (N, T, C)
            targets     (numpy.array): the integer labels, shape (N,) or (N, T)

        Returns:
            numpy.float32: the fraction of positions whose largest logit is at the label
        """

        labels = self.prepare_labels(predictions, targets)

        return B.mean(B.argmax(predictions, axis = -1) == labels)

    @property
    def objective_name(self):
        return self.__class__.__name__


class MaskedSparseCategoricalCrossEntropy(SparseCategoricalCrossEntropy):

    """
    **Masked Sparse Categorical Cross Entropy**

    As Sparse Categorical Cross Entropy (LOGITS in, integer labels, no softmax layer),
    except that a label of ignore_label = -1 marks a position that is ignored: it
    gives no loss, exactly zero gradient and is not counted in the accuracy. It is
    meant for padded sequences, where the padded target positions get the label -1
    (see seq2seq_pairs with pad_token). Without a label -1 it equals
    Sparse Categorical Cross Entropy.

    With z the logits of shape (N, C) or (N, T, C), y the labels of shape (N,) or
    (N, T) and R the set of positions with y >= 0:

        loss        = -1/N * sum over R of log p[..., y]
        d loss / dz = (softmax(z) - onehot(y)) / N at the positions of R, exactly 0 elsewhere
        accuracy    = mean over R of (argmax(z) == y), 0.0 when R is empty

    When every label is ignored the loss is 0.0 and the gradient is all zeros. A label
    below -1 or at or above C raises IndexError, labels of the wrong shape and logits
    that are not 2-D or 3-D raise ValueError.

    References:
        [1] Cross Entropy
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Cross_entropy
    """

    ignore_label = -1 # the label of a position that is ignored

    def prepare_labels(self, predictions, targets):

        """ checks the logits and labels and returns the labels as an int64 array (ignored positions still hold -1) """

        if B.ndim(predictions) not in (2, 3):
            raise ValueError('logits must be 2-D (N, C) or 3-D (N, T, C), got {} dimension(s)'.format(B.ndim(predictions)))

        labels = B.asarray(targets, dtype = MaskedSparseCategoricalCrossEntropy.label_dtype)

        if B.shape(labels) != B.shape(predictions)[:-1]:
            raise ValueError('labels must have shape {} for logits of shape {}, got {}'.format(B.shape(predictions)[:-1],
                                                                                               B.shape(predictions),
                                                                                               B.shape(labels)))

        if bool(B.any(labels < self.ignore_label)) or bool(B.any(labels >= B.shape(predictions)[-1])):
            raise IndexError('labels must be {} or in [0, {})'.format(self.ignore_label, B.shape(predictions)[-1]))

        return labels

    def real_positions(self, labels, dtype):

        """ an array of ones at the positions with a label of at least 0 and zeros at the ignored ones """

        return B.astype(labels != self.ignore_label, dtype)

    def loss(self, predictions, targets, np_type):

        """
        Applies the loss to logits and integer labels provided, over the positions whose label is not -1

        Args:
            predictions (numpy.array): the logits, shape (N, C) or (N, T, C)
            targets     (numpy.array): the integer labels, shape (N,) or (N, T), -1 for an ignored position

        Returns:
            numpy.array: -1/N * the sum of log p[y] over the positions that are not ignored
        """

        labels = self.prepare_labels(predictions, targets)
        real   = self.real_positions(labels, B.dtype(predictions))
        safe   = B.where(labels != self.ignore_label, labels, B.zeros_like(labels))

        shifted   = predictions - B.max(B.detach(predictions), axis = -1, keepdims = True)
        log_probs = shifted - B.log(B.sum(B.exp(shifted), axis = -1, keepdims = True))
        picked    = B.squeeze(B.take_along_axis(log_probs, B.expand_dims(safe, -1), axis = -1), axis = -1)

        return B.divide(-B.sum(picked * real), B.shape(predictions)[0])

    def derivative(self, predictions, targets, np_type):

        """
        Applies the derivative to logits and integer labels provided: (softmax - onehot) / N at the positions
        that are not ignored, exactly 0 at the ignored ones

        Args:
            predictions (numpy.array): the logits, shape (N, C) or (N, T, C)
            targets     (numpy.array): the integer labels, shape (N,) or (N, T), -1 for an ignored position

        Returns:
            numpy.array: the derivative, of the shape of the logits
        """

        labels = self.prepare_labels(predictions, targets)
        real   = B.expand_dims(self.real_positions(labels, B.dtype(predictions)), -1)

        exponents = B.exp(predictions - B.max(predictions, axis = -1, keepdims = True))
        softmax   = B.divide(exponents, B.sum(exponents, axis = -1, keepdims = True))
        one_hot   = B.astype(B.expand_dims(labels, -1) == B.arange(B.shape(predictions)[-1]), B.dtype(predictions))

        return B.divide((softmax - one_hot) * real, B.shape(predictions)[0])

    def accuracy(self, predictions, targets):

        """
        Calculates the accuracy over the positions that are not ignored given logits and labels

        Args:
            predictions (numpy.array): the logits, shape (N, C) or (N, T, C)
            targets     (numpy.array): the integer labels, shape (N,) or (N, T), -1 for an ignored position

        Returns:
            the fraction of those positions whose largest logit is at the label, 0.0 when there is none
        """

        labels = self.prepare_labels(predictions, targets)
        real   = self.real_positions(labels, B.dtype(predictions))
        hits   = B.astype(B.argmax(predictions, axis = -1) == labels, B.dtype(predictions))
        count  = B.sum(real)

        return B.sum(hits * real) / B.maximum(count, B.ones_like(count))


class ObjectiveFunction:

    _functions = {
        'svm'                         : HingeLoss,
        'hinge'                       : HingeLoss,
        'hinge_loss'                  : HingeLoss,
        'huber'                       : HuberLoss,
        'huber_loss'                  : HuberLoss,        
        'kld'                         : KLDivergence,
        'kullback_leibler_divergence' : KLDivergence,
        'mse'                         : MeanSquaredError,
        'mean_squared_error'          : MeanSquaredError,
        'hld'                         : HellingerDistance,
        'hellinger_distance'          : HellingerDistance,
        'bce'                         : BinaryCrossEntropy,
        'binary_crossentropy'         : BinaryCrossEntropy,
        'cce'                         : CategoricalCrossEntropy,
        'categorical_crossentropy'    : CategoricalCrossEntropy,
        'scce'                        : SparseCategoricalCrossEntropy,
        'sparse_categorical_crossentropy' : SparseCategoricalCrossEntropy,
        'masked_scce'                 : MaskedSparseCategoricalCrossEntropy,
        'masked_sparse_categorical_crossentropy' : MaskedSparseCategoricalCrossEntropy
    }

    def __init__(self, name):
        if name not in self._functions.keys():
            raise Exception('Objective function must be either one of the following: {}.'.format(', '.join(self._functions.keys())))
        self.objective_func = self._functions[name]()

    @property
    def name(self):
        return self.objective_func.objective_name

    @property
    def label_dtype(self):
        """ the dtype name the labels must have, or None when they are converted to the float type """
        return getattr(self.objective_func, 'label_dtype', None)

    def forward(self, predictions, targets, np_type = 'float32'):
        return self.objective_func.loss(predictions, targets, np_type)

    def backward(self, predictions, targets, np_type = 'float32'):
        return self.objective_func.derivative(predictions, targets, np_type)

    def accuracy(self, predictions, targets):
        return self.objective_func.accuracy(predictions, targets)
