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
        'categorical_crossentropy'    : CategoricalCrossEntropy
    }

    def __init__(self, name):
        if name not in self._functions.keys():
            raise Exception('Objective function must be either one of the following: {}.'.format(', '.join(self._functions.keys())))
        self.objective_func = self._functions[name]()

    @property
    def name(self):
        return self.objective_func.objective_name

    def forward(self, predictions, targets, np_type = 'float32'):
        return self.objective_func.loss(predictions, targets, np_type)

    def backward(self, predictions, targets, np_type = 'float32'):
        return self.objective_func.derivative(predictions, targets, np_type)

    def accuracy(self, predictions, targets):
        return self.objective_func.accuracy(predictions, targets)
