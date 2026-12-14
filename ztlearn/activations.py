# -*- coding: utf-8 -*-

from ztlearn import backend as B


class ELU:

    """
    **Exponential Linear Units (ELUs)**

    ELUs are exponential functions which have negative values that allow them to
    push mean unit activations closer to zero like batch normalization but  with
    lower computational complexity.

    References:
        [1] Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)
            * [Djork-Arné Clevert et. al., 2016] https://arxiv.org/abs/1511.07289
            * [PDF] https://arxiv.org/pdf/1511.07289.pdf

    Args:
        alpha (float32): controls the value to which an ELU saturates for negative net inputs
    """

    def __init__(self, activation_dict):
        self.alpha = activation_dict['alpha'] if 'alpha' in activation_dict else 0.1

    def activation(self, input_signal):

        """
        ELU activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the ELU function applied to the input
        """

        return B.where(input_signal >= 0.0, input_signal, B.multiply(B.expm1(input_signal), self.alpha))

    def derivative(self, input_signal):

        """
        ELU derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the ELU derivative applied to the input
        """

        return B.where(input_signal >= 0.0, 1, self.activation(input_signal) + self.alpha)

    @property
    def activation_name(self):
        return self.__class__.__name__


class SELU:

    """
    **Scaled Exponential Linear Units (SELUs)**

    SELUs are activations which induce self-normalizing properties and are  used
    in Self-Normalizing Neural Networks (SNNs). SNNs  enable high-level abstract
    representations that  tend to  automatically  converge towards zero mean and
    unit variance.

    References:
        [1] Self-Normalizing Neural Networks (SELUs)
            * [Klambauer, G., et. al., 2017] https://arxiv.org/abs/1706.02515
            * [PDF] https://arxiv.org/pdf/1706.02515.pdf
    Args:
        ALPHA (float32)  : 1.6732632423543772848170429916717
        _LAMBDA (float32): 1.0507009873554804934193349852946
    """

    ALPHA   = 1.6732632423543772848170429916717
    _LAMBDA = 1.0507009873554804934193349852946

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        SELU activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the SELU function applied to the input
        """

        return SELU._LAMBDA * B.where(input_signal >= 0.0,
                                                            input_signal,
                                                            B.multiply(SELU.ALPHA, B.exp(input_signal)) - SELU.ALPHA)

    def derivative(self, input_signal):

        """
        SELU derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the SELU derivative applied to the input
        """

        return SELU._LAMBDA * B.where(input_signal >= 0.0,
                                                            1.0,
                                                            B.multiply(B.exp(input_signal), SELU.ALPHA))

    @property
    def activation_name(self):
        return self.__class__.__name__


class ReLU:

    """
    **Rectified Linear Units (ReLUs)**

    Rectifying neurons are an  even better model of biological  neurons yielding
    equal or better performance than hyperbolic tangent networks in-spite of the
    hard non-linearity  and  non-differentiability at zero hence creating sparse
    representations with true zeros which seem remarkably suitable for naturally
    sparse data.

    References:
        [1] Deep Sparse Rectifier Neural Networks
            * [Xavier Glorot., et. al., 2011] http://proceedings.mlr.press/v15/glorot11a.html
            * [PDF] http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf

        [2] Delving Deep into Rectifiers
            * [Kaiming He, et. al., 2015] https://arxiv.org/abs/1502.01852
            * [PDF] https://arxiv.org/pdf/1502.01852.pdf
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        ReLU activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the ReLU function applied to the input
        """

        return B.where(input_signal >= 0.0, input_signal, 0.0)

    def derivative(self, input_signal):

        """
        ReLU derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the ReLU derivative applied to the input
        """

        return B.where(input_signal >= 0.0, B.ones_like(input_signal), B.zeros_like(input_signal))

    @property
    def activation_name(self):
        return self.__class__.__name__


class TanH:

    """
    **Tangent Hyperbolic (TanH)**

    The Tangent Hyperbolic function, a rescaled  version of the sigmoid function
    that produces  outputs in scale of  [-1, +1]. As  an  activation function it
    gives an output for every input value hence making is a continuous function.

    References:
        [1] Hyperbolic Functions
            * [Mathematics Education Centre] https://goo.gl/4Dkkrd
            * [PDF] https://goo.gl/xPSnif
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        TanH activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the TanH function applied to the input
        """

        return B.tanh(input_signal)

    def derivative(self, input_signal):

        """
        TanH derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the TanH derivative applied to the input
        """

        return 1 - B.square(self.activation(input_signal))

    def derivative_from_output(self, output_signal):

        """
        TanH derivative computed from the already computed output t = tanh(x): 1 - t^2

        Args:
            output_signal (numpy.array): the output of the TanH activation

        Returns:
            numpy.array: the TanH derivative at the input that gave this output
        """

        return 1 - B.square(output_signal)

    @property
    def activation_name(self):
        return self.__class__.__name__


class Sigmoid:

    """
    **Sigmoid Activation Function**

    A Sigmoid function, often used as  the output activation function for binary
    classification problems as it  outputs  values that  are in the range (0, 1).
    Sigmoid functions are real-valued and differentiable, producing a curve that
    is 'S-shaped' and feature one local minimum, and one local maximum

    References:
        [1] The influence of the sigmoid function parameters on the speed of backpropagation learning
            * [PDF] https://goo.gl/MavJjj
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        Sigmoid activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the Sigmoid function applied to the input
        """

        # with e = exp(-|x|): sigmoid(x) = 1 / (1 + e) for x >= 0 and e / (1 + e) for x < 0, so exp never overflows.
        # -|x| is written as where(x >= 0, -x, x) so that its derivative at 0 is not lost (the derivative of abs there is 0)
        non_negative = input_signal >= 0
        e            = B.exp(B.where(non_negative, -input_signal, input_signal))

        return B.where(non_negative, 1.0, e) / (1.0 + e)

    def derivative_from_output(self, output_signal):

        """
        Sigmoid derivative computed from the already computed output s = sigmoid(x): s * (1 - s)

        Args:
            output_signal (numpy.array): the output of the Sigmoid activation

        Returns:
            numpy.array: the Sigmoid derivative at the input that gave this output
        """

        return B.multiply(output_signal, 1 - output_signal)

    def derivative(self, input_signal):

        """
        Sigmoid derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the Sigmoid derivative applied to the input
        """

        return self.derivative_from_output(self.activation(input_signal))

    @property
    def activation_name(self):
        return self.__class__.__name__


class SoftPlus:

    """
    **SoftPlus Activation Function**

    A Softplus function  is a smooth approximation to the rectifier linear units
    (ReLUs). Near point 0, it is  smooth and differentiable and produces outputs
    in scale of (0, +inf).

    References:
        [1] Incorporating Second-Order Functional Knowledge for Better Option Pricing
            * [Charles Dugas, et. al., 2001] https://goo.gl/z3jeYc
            * [PDF] https://goo.gl/z3jeYc
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        SoftPlus activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the SoftPlus function applied to the input
        """

        return B.logaddexp(0, input_signal)

    def derivative(self, input_signal):

        """
        SoftPlus derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the SoftPlus derivative applied to the input
        """

        return B.exp(-B.logaddexp(0, -input_signal)) # the sigmoid, written out so no Sigmoid object is made per call

    @property
    def activation_name(self):
        return self.__class__.__name__


class Softmax:

    """
    **Softmax Activation Function**

    The Softmax Activation Function is a generalization of the logistic function
    that  squashes  the outputs of each  unit to real values in the range [0, 1]
    but it  also  divides each output such that  the total sum of the outputs is
    equal to 1.

    References:
        [1] Softmax Regression
            * [UFLDL Tutorial] https://goo.gl/1qgqdg

        [2] Deep Learning using Linear Support Vector Machines
            * [Yichuan Tang, 2015] https://arxiv.org/abs/1306.0239
            * [PDF] https://arxiv.org/pdf/1306.0239.pdf

        [3] Probabilistic Interpretation of Feedforward Network Outputs
            * [Mario Costa, 1989] [PDF] https://goo.gl/ZhBY4r
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        Softmax activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the Softmax function applied to the input
        """

        probs = B.exp(input_signal - B.max(input_signal, axis = -1, keepdims = True))

        return probs / B.sum(probs, axis = -1, keepdims = True)

    def backward(self, input_signal, grad):

        """
        Softmax gradient applied to the upstream gradient provided: the full Jacobian along the last axis

        Args:
            input_signal (numpy.array): the input numpy array
            grad         (numpy.array): the gradient with respect to the softmax output

        Returns:
            numpy.array: the gradient with respect to the input signal
        """

        output_signal = self.activation(input_signal)

        return output_signal * (grad - B.sum(grad * output_signal, axis = -1, keepdims = True))

    @property
    def activation_name(self):
        return self.__class__.__name__


class LeakyReLU:

    """
    **LeakyReLU Activation Functions**

    Leaky ReLUs allow a small non-zero gradient to propagate through the network
    when the  unit is  not active  hence  avoiding bottlenecks that can  prevent
    learning in the Neural Network.

    References:
        [1] Rectifier Nonlinearities Improve Neural Network Acoustic Models
            * [Andrew L. Mass, et. al., 2013] https://goo.gl/k9fhEZ
            * [PDF] https://goo.gl/v48yXT

        [2] Empirical Evaluation of Rectified Activations in Convolutional Network
            * [Bing Xu, et. al., 2015] https://arxiv.org/abs/1505.00853
            * [PDF] https://arxiv.org/pdf/1505.00853.pdf

    Args:
        alpha (float32): provides for a small non-zero gradient (e.g. 0.01) when the unit is not active.
    """

    def __init__(self, activation_dict):
        self.alpha = activation_dict['alpha'] if 'alpha' in activation_dict else 0.01

    def activation(self, input_signal):

        """
        LeakyReLU activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the LeakyReLU function applied to the input
        """

        return B.where(input_signal >= 0, input_signal, B.multiply(input_signal, self.alpha))

    def derivative(self, input_signal):

        """
        LeakyReLU derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the LeakyReLU derivative applied to the input
        """

        return B.where(input_signal >= 0, B.ones_like(input_signal), self.alpha * B.ones_like(input_signal))

    @property
    def activation_name(self):
        return self.__class__.__name__


class ElliotSigmoid:

    """
    **Elliot Sigmoid Activation Function**

    Elliot Sigmoid squashes each element of the input from  the interval ranging
    [-inf, inf] to the interval ranging [-1, 1] with an 'S-shaped' function. The
    fucntion is fast to  calculate  on simple  computing hardware as it does not
    require any exponential or trigonometric functions

    References:
        [1] A better Activation Function for Artificial Neural Networks
            * [David L. Elliott, et. al., 1993] https://goo.gl/qqBdne
            * [PDF] https://goo.gl/fPLPcr
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        ElliotSigmoid activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the ElliotSigmoid function applied to the input
        """

        return B.multiply(input_signal, 0.5) / (1 + B.abs(input_signal)) + 0.5

    def derivative(self, input_signal):

        """
        ElliotSigmoid derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the ElliotSigmoid derivative applied to the input
        """

        return 0.5 / B.square(1 + B.abs(input_signal))

    @property
    def activation_name(self):
        return self.__class__.__name__


class Linear:

    """
    **Linear Activation Function**

    Linear Activation  applies  identity  operation on your  data such  that the
    output data is  proportional to the input data. The function always  returns
    the same value that was used as its argument.

    References:
        [1] Identity Function
            * [Wikipedia Article] https://en.wikipedia.org/wiki/Identity_function
    """

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        Linear activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the Linear function applied to the input
        """

        return input_signal

    def derivative(self, input_signal):

        """
        Linear derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the Linear derivative applied to the input
        """

        return B.ones_like(input_signal)

    @property
    def activation_name(self):
        return self.__class__.__name__


class GELU:

    """
    **Gaussian Error Linear Unit (GELU)**

    GELU weights its input by the value of the standard normal  cumulative
    distribution function at the input:  f(x) = x * Phi(x)  with
    Phi(x) = (1 + erf(x / sqrt(2))) / 2.  Its derivative is
    Phi(x) + x * exp(-x^2 / 2) / sqrt(2 * pi).  This is the exact form, not
    the tanh approximation.

    References:
        [1] Gaussian Error Linear Units (GELUs)
            * [Dan Hendrycks, Kevin Gimpel, 2016] https://arxiv.org/abs/1606.08415
            * [PDF] https://arxiv.org/pdf/1606.08415.pdf
    """

    _SQRT_2    = 1.4142135623730951
    _SQRT_2_PI = 2.5066282746310002

    def __init__(self, activation_dict): pass

    def activation(self, input_signal):

        """
        GELU activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the GELU function applied to the input
        """

        return input_signal * (0.5 * (1.0 + B.erf(input_signal / GELU._SQRT_2)))

    def derivative(self, input_signal):

        """
        GELU derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the GELU derivative applied to the input
        """

        cdf = 0.5 * (1.0 + B.erf(input_signal / GELU._SQRT_2))
        pdf = B.exp(-0.5 * input_signal * input_signal) / GELU._SQRT_2_PI

        return cdf + input_signal * pdf

    @property
    def activation_name(self):
        return self.__class__.__name__


class SiLU:

    """
    **Sigmoid Linear Unit (SiLU, swish)**

    SiLU multiplies its input by the sigmoid of the input:  f(x) = x * s(x)
    with s(x) = 1 / (1 + exp(-x)).  Its derivative is
    s(x) * (1 + x * (1 - s(x))).  It is registered as 'silu' and 'swish'.

    References:
        [1] Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning
            * [Stefan Elfwing, et. al., 2017] https://arxiv.org/abs/1702.03118
        [2] Searching for Activation Functions
            * [Prajit Ramachandran, et. al., 2017] https://arxiv.org/abs/1710.05941
    """

    def __init__(self, activation_dict): pass

    def sigmoid(self, input_signal):
        # the overflow free form of Sigmoid.activation
        non_negative = input_signal >= 0
        e            = B.exp(B.where(non_negative, -input_signal, input_signal))

        return B.where(non_negative, 1.0, e) / (1.0 + e)

    def activation(self, input_signal):

        """
        SiLU activation applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the SiLU function applied to the input
        """

        return input_signal * self.sigmoid(input_signal)

    def derivative(self, input_signal):

        """
        SiLU derivative applied to input provided

        Args:
            input_signal (numpy.array): the input numpy array

        Returns:
            numpy.array: the output of the SiLU derivative applied to the input
        """

        s = self.sigmoid(input_signal)

        return s * (1.0 + input_signal * (1.0 - s))

    @property
    def activation_name(self):
        return self.__class__.__name__


class ActivationFunction:

    _functions = {
        'gelu'           : GELU,
        'silu'           : SiLU,
        'swish'          : SiLU,
        'elu'            : ELU,
        'selu'           : SELU,
        'relu'           : ReLU,
        'tanh'           : TanH,
        'linear'         : Linear,
        'identity'       : Linear,
        'sigmoid'        : Sigmoid,
        'softmax'        : Softmax,
        'softplus'       : SoftPlus,
        'leaky_relu'     : LeakyReLU,
        'elliot_sigmoid' : ElliotSigmoid
    }

    def __init__(self, name, activation_dict = {}):
        if name not in self._functions.keys():
            raise Exception('Activation function must be either one of the following: {}.'.format(', '.join(self._functions.keys())))
        self.activation_func = self._functions[name](activation_dict)

    @property
    def name(self):
        return self.activation_func.activation_name

    def forward(self, input_signal):
        return self.activation_func.activation(input_signal)

    def backward(self, input_signal, grad):
        # activations with a full Jacobian (softmax) define backward; the others are elementwise
        if hasattr(self.activation_func, 'backward'):
            return self.activation_func.backward(input_signal, grad)

        return grad * self.activation_func.derivative(input_signal)

    @property
    def is_elementwise(self):
        # False for activations with a full Jacobian (softmax), which define backward themselves
        return not hasattr(self.activation_func, 'backward')

    def elementwise_derivative(self, input_signal, output_signal):
        # the elementwise derivative at input_signal, whose output is output_signal: taken from the output when the
        # activation can (sigmoid, tanh), from the input otherwise
        if not self.is_elementwise:
            raise NotImplementedError('{} is not elementwise'.format(self.name))

        if hasattr(self.activation_func, 'derivative_from_output'):
            return self.activation_func.derivative_from_output(output_signal)

        return self.activation_func.derivative(input_signal)

    def derivative_from_output(self, output_signal, grad = None):
        # the derivative of an elementwise activation from its output; only Sigmoid and TanH define it
        if not hasattr(self.activation_func, 'derivative_from_output'):
            raise NotImplementedError('{} has no derivative_from_output'.format(self.name))

        derivative = self.activation_func.derivative_from_output(output_signal)

        return derivative if grad is None else grad * derivative
