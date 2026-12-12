# -*- coding: utf-8 -*-

import numbers

from ztlearn import backend as B

from .decayers import DecayFunction as decayer


class Optimizer(object):

    """
    The base of every optimizer. ``step`` updates the trainable parameters that have a gradient.
    The state of an optimizer (moments, velocities, caches) and the step count are kept inside
    the optimizer, per ``Parameter.name``. Subclasses implement ``update_rule``.
    """

    owner = None # the model this optimizer was compiled into, if any

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.parameter_states = {} # Parameter.name -> {'t': step count, 'state': dict of arrays}

    @property
    def optimization_name(self):
        return self.__class__.__name__

    def get_learning_rate(self, current_epoch):
        self.min_lr     = self.min_lr     if hasattr(self, 'min_lr')     else 0
        self.max_lr     = self.max_lr     if hasattr(self, 'max_lr')     else float('inf')
        self.decay_rate = self.decay_rate if hasattr(self, 'decay_rate') else 1e-6
        self.decay_func = self.decay_func if hasattr(self, 'decay_func') else 'inverse'
        self.decay_lr   = self.decay_lr   if hasattr(self, 'decay_lr')   else True

        if self.decay_lr is False: return float(self.lr)

        if current_epoch == 1: return float(self.lr)

        if hasattr(self, 'step_size') and isinstance(self.step_size, numbers.Integral):

            return float(decayer(self.lr,
                                          self.decay_func,
                                          self.decay_rate,
                                          current_epoch,
                                          self.min_lr,
                                          self.max_lr,
                                          self.step_size).decompose)

        return float(decayer(self.lr,
                                      self.decay_func,
                                      self.decay_rate,
                                      current_epoch,
                                      self.min_lr,
                                      self.max_lr).decompose)

    def update_rule(self, value, grad, state, step_count, lr):
        """
        The update of one parameter. Returns (new value, new state dict) and changes neither
        ``value`` nor ``state``.
        """
        raise NotImplementedError

    def step(self, parameters, epoch_num = 0):
        """
        Update every parameter that is trainable and has a gradient. State and step count are
        kept per parameter name; skipped parameters keep both. ``p.grad`` is left as it is.
        Raises ValueError, before anything is updated, for duplicate names or a gradient whose
        shape differs from the value's.
        """

        parameters = list(parameters)
        seen       = set()
        for p in parameters:
            if p.name in seen:
                raise ValueError('optimizer step: two parameters are named {!r}'.format(p.name))
            seen.add(p.name)

            if p.grad is not None and B.shape(p.grad) != B.shape(p.value):
                raise ValueError('optimizer step: gradient of {!r} has shape {} but its value has shape {}'.format(
                                  p.name, B.shape(p.grad), B.shape(p.value)))

        lr      = self.get_learning_rate(epoch_num)
        updates = []
        for p in parameters:
            if not p.trainable or p.grad is None:
                continue

            record     = self.parameter_states.get(p.name, {'t': 0, 'state': {}})
            step_count = record['t'] + 1
            new_value, new_state = self.update_rule(B.asarray(p.value), B.asarray(p.grad), record['state'], step_count, lr)

            updates.append((p, new_value, {'t': step_count, 'state': new_state}))

        # commit only after every update was computed
        for p, new_value, new_record in updates:
            p.value                       = new_value
            self.parameter_states[p.name] = new_record


class GD:

    """
    **Gradient Descent (GD)**

    GD optimizes parameters theta of an objective function J(theta) by  updating
    all of the  training samples in the  dataset. The update is perfomed in  the
    opposite  direction of  the  gradient of the  objective  function  d/d_theta
    J(theta) - with respect  to  the parameters (theta).  The learning rate  eta
    helps determine the size of teh steps we take to the minima

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf
    """

    def __init__(self): pass


class SGD(Optimizer):

    """
    **Stochastic Gradient Descent (SGD)**

    SGD optimizes parameters theta of an objective function J(theta) by updating
    each of the training samples inputs(i) and targets(i) for all samples in the
    dataset. The update is perfomed in the opposite direction of the gradient of
    the objective function d/d_theta J(theta) - with respect  to the  parameters
    (theta). The learning rate eta helps determine the size of the steps we take
    to the minima

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] Large-Scale Machine Learning with Stochastic Gradient Descent
            * [Leon Botou, 2011][PDF] http://leon.bottou.org/publications/pdf/compstat-2010.pdf

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(SGD, self).__init__(**kwargs)
        self.lr = kwargs['lr'] if 'lr' in kwargs else 0.01

    def update_rule(self, value, grad, state, step_count, lr):
        return value - lr * grad, {}


class SGDMomentum(Optimizer):

    """
    **Stochastic Gradient Descent with Momentum (SGDMomentum)**

    The objective function  regularly forms  places on  the contour map in which
    the surface  curves more steeply  than  others (ravines). Standard SGD  will
    tend to  oscillate across the  narrow  ravine since  the  negative  gradient
    will  point  down one  of  the  steep  sides  rather than  along the  ravine
    towards  the  optimum.  Momentum  hepls to  push the  objective more quickly
    along the shallow ravine towards the global minima

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] On the Momentum Term in Gradient Descent Learning Algorithms
            * [Ning Qian, 199] https://goo.gl/7fhr14
            * [PDF] https://goo.gl/91HtDt

        [3] Two problems with backpropagation and other steepest-descent learning procedures for networks.
            * [Sutton, R. S., 1986][PDF] https://goo.gl/M3VFM1

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(SGDMomentum, self).__init__(**kwargs)
        self.lr       = kwargs['lr']       if 'lr'       in kwargs else 0.01
        self.momentum = kwargs['momentum'] if 'momentum' in kwargs else 0.1

    def update_rule(self, value, grad, state, step_count, lr):
        velocity = self.momentum * state.get('velocity', 0.) - lr * grad

        return value + velocity, {'velocity': velocity}


class Adam(Optimizer):

    """
    **Adaptive Moment Estimation (Adam)**

    Adam computes adaptive  learning rates for by  updating each of the training
    samples while storing  an  exponentially  decaying  average of past  squared
    gradients. Adam  also  keeps  an  exponentially  decaying  average  of  past
    gradients.

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] Adam: A Method for Stochastic Optimization
            * [Diederik P. Kingma et. al., 2014] https://arxiv.org/abs/1412.6980
            * [PDF] https://arxiv.org/pdf/1412.6980.pdf

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(Adam, self).__init__(**kwargs)
        self.lr      = kwargs['lr']      if 'lr'      in kwargs else 0.001
        self.epsilon = kwargs['epsilon'] if 'epsilon' in kwargs else 1e-8
        self.beta1   = kwargs['beta1']   if 'beta1'   in kwargs else 0.9
        self.beta2   = kwargs['beta2']   if 'beta2'   in kwargs else 0.999

    def update_rule(self, value, grad, state, step_count, lr):
        m = self.beta1 * state.get('m', 0.) + (1 - self.beta1) * grad
        v = self.beta2 * state.get('v', 0.) + (1 - self.beta2) * B.square(grad)

        m_hat = m / (1 - (self.beta1 ** step_count))
        v_hat = v / (1 - (self.beta2 ** step_count))

        return value - lr * m_hat / (B.sqrt(v_hat) + self.epsilon), {'m': m, 'v': v}


class Adamax(Optimizer):

    """
    **Admax**

    AdaMax is a variant of Adam based on the infinity norm. The Adam update rule
    for individual weights is to scale their gradients inversely proportional to
    a (scaled) L2  norm of  their  individual c urrent and  past  gradients. For
    Adamax we generalize the L2 norm based update rule to a Lp norm based update
    rule. These variants are numerically unstable for large p.  but have special
    cases where as p tens to infinity, a simple and stable algorithm emerges.

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] Adam: A Method for Stochastic Optimization
            * [Diederik P. Kingma et. al., 2014] https://arxiv.org/abs/1412.6980
            * [PDF] https://arxiv.org/pdf/1412.6980.pdf

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(Adamax, self).__init__(**kwargs)
        self.lr      = kwargs['lr']      if 'lr'      in kwargs else 0.02
        self.epsilon = kwargs['epsilon'] if 'epsilon' in kwargs else 1e-8
        self.beta1   = kwargs['beta1']   if 'beta1'   in kwargs else 0.9
        self.beta2   = kwargs['beta2']   if 'beta2'   in kwargs else 0.999

    def update_rule(self, value, grad, state, step_count, lr):
        m = self.beta1 * state.get('m', 0.) + (1 - self.beta1) * grad
        u = B.maximum(self.beta2 * state.get('u', 0.), B.abs(grad))

        lr_t = lr / (1 - (self.beta1 ** step_count))

        return value - lr_t * m / (u + self.epsilon), {'m': m, 'u': u}


class AdaGrad(Optimizer):

    """
    **Adaptive Gradient Algorithm (AdaGrad)**

    AdaGrad is an  optimization method  that  allows  different  step  sizes for
    different  features.  It increases  the  influence of  rare  but informative
    features

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] Adaptive Subgradient Methods for Online Learning and Stochastic Optimization
            * [John Duchi et. al., 2011] http://jmlr.org/papers/v12/duchi11a.html
            * [PDF] http://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(AdaGrad, self).__init__(**kwargs)
        self.lr      = kwargs['lr']      if 'lr'      in kwargs else 0.01
        self.epsilon = kwargs['epsilon'] if 'epsilon' in kwargs else 1e-8

    def update_rule(self, value, grad, state, step_count, lr):
        cache = state.get('cache', 0.) + B.square(grad)

        return value - lr * grad / (B.sqrt(cache) + self.epsilon), {'cache': cache}


class Adadelta(Optimizer):

    """
    **An Adaptive Learning Rate Method (Adadelta)**

    Adadelta is an extension of Adagrad that seeks to avoid setting  the learing
    rate to an aggresively  monotonically  decreasing rate. This is achieved via
    a dynamic learning rate i.e a diffrent learning  rate is computed  for  each
    training sample

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] ADADELTA: An Adaptive Learning Rate Method
            * [Matthew D. Zeiler, 2012] https://arxiv.org/abs/1212.5701
            * [PDF] https://arxiv.org/pdf/1212.5701.pdf

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(Adadelta, self).__init__(**kwargs)
        self.lr      = kwargs['lr']      if 'lr'      in kwargs else 1.0
        self.epsilon = kwargs['epsilon'] if 'epsilon' in kwargs else 1e-6
        self.rho     = kwargs['rho']     if 'rho'     in kwargs else 0.9

    def update_rule(self, value, grad, state, step_count, lr):
        cache = self.rho * state.get('cache', 0.) + (1 - self.rho) * B.square(grad)
        delta = state.get('delta', 0.)

        update = ((delta + self.epsilon) ** 0.5) / B.sqrt(cache + self.epsilon) * grad # delta starts as a Python float
        delta  = self.rho * delta + (1 - self.rho) * B.square(update)

        return value - lr * update, {'cache': cache, 'delta': delta}


class RMSprop(Optimizer):

    """
    **Root Mean Squared Propagation (RMSprop)**

    RMSprop utilizes  the magnitude of recent gradients to  normalize  gradients.
    A moving average over the root mean squared (RMS) gradients is kept and then
    divided by  the current  gradient. Parameters are  recomended to  be  set as
    follows rho = 0.9 and eta (learning rate) = 0.001

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] Lecture 6.5 - rmsprop, COURSERA: Neural Networks for Machine Learning
            * [Tieleman, T. and Hinton, G. 2012][PDF] https://goo.gl/Dhkvpk

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(RMSprop, self).__init__(**kwargs)
        self.lr      = kwargs['lr']      if 'lr'      in kwargs else 0.001
        self.epsilon = kwargs['epsilon'] if 'epsilon' in kwargs else 1e-6
        self.rho     = kwargs['rho']     if 'rho'     in kwargs else 0.9

    def update_rule(self, value, grad, state, step_count, lr):
        cache = self.rho * state.get('cache', 0.) + (1 - self.rho) * B.square(grad)

        return value - lr * grad / (B.sqrt(cache) + self.epsilon), {'cache': cache}


class NesterovAcceleratedGradient(Optimizer):

    """
    **Nesterov Accelerated Gradient (NAG)**

    NAG is an improvement in SGDMomentum where the the previous parameter values
    are smoothed and a gradient  descent  step is taken from this smoothed value.
    This enables a more intelligent way of arriving at the minima

    References:
        [1] An overview of gradient descent optimization algorithms
            * [Sebastien Ruder, 2016] https://arxiv.org/abs/1609.04747
            * [PDF] https://arxiv.org/pdf/1609.04747.pdf

        [2] A method for unconstrained convex minimization problem with the rate of convergence
            * [Nesterov, Y. 1983][PDF] https://goo.gl/X8313t

        [3] Nesterov's Accelerated Gradient and Momentum as approximations to Regularised Update Descent
            * [Aleksandar Botev, 2016] https://arxiv.org/abs/1607.01981
            * [PDF] https://arxiv.org/pdf/1607.01981.pdf

    Args:
        kwargs: Arbitrary keyword arguments.
    """

    def __init__(self, **kwargs):
        super(NesterovAcceleratedGradient, self).__init__(**kwargs)
        self.lr            = kwargs['lr']       if 'lr'       in kwargs else 0.001
        self.momentum      = kwargs['momentum'] if 'momentum' in kwargs else 0.9

    def update_rule(self, value, grad, state, step_count, lr):
        velocity_prev = state.get('velocity', 0.)
        velocity      = self.momentum * velocity_prev - lr * grad

        return value - self.momentum * velocity_prev + (1 + self.momentum) * velocity, {'velocity': velocity}


class OptimizationFunction:

    _optimizers = {
        'sgd'          : SGD,
        'adam'         : Adam,
        'adamax'       : Adamax,
        'adagrad'      : AdaGrad,
        'rmsprop'      : RMSprop,
        'adadelta'     : Adadelta,
        'sgd_momentum' : SGDMomentum,
        'nestrov'      : NesterovAcceleratedGradient
    }

    @classmethod
    def resolve(cls, spec):
        """
        Turn a specification into an Optimizer: an instance is returned as it is, a registry name
        or a register_opt dict gives a new instance, and {} or None gives a default SGD.
        """

        if isinstance(spec, Optimizer):
            return spec

        if spec is None or (isinstance(spec, dict) and not spec):
            return SGD()

        if isinstance(spec, str):
            if spec not in cls._optimizers:
                raise Exception('Optimization function must be either one of the following: {}.'.format(', '.join(cls._optimizers.keys())))
            return cls._optimizers[spec]()

        if isinstance(spec, dict):
            if spec.get('optimizer_name') not in cls._optimizers:
                raise Exception('Optimization function must be either one of the following: {}.'.format(', '.join(cls._optimizers.keys())))
            return cls._optimizers[spec['optimizer_name']](**spec)

        raise TypeError('optimizer must be an Optimizer instance, a name, a register_opt dict or None, got {}'.format(type(spec).__name__))


def register_opt(**kwargs):

    # ensure that key optimizer_name is present
    if 'optimizer_name' not in kwargs:
        raise Exception('optimizer_name must be included in the register_opt func to deduce the optimization type to be used')

    allowed_kwargs = {
        'lr',
        'rho',
        'beta2',
        'beta1',
        'epsilon',
        'epsilon',
        'decay_lr',
        'momentum',
        'velocity',
        'step_size',
        'decay_rate',
        'decay_func',
        'optimizer_name'
    }

    for kwrd in kwargs:
        if kwrd not in allowed_kwargs:
            raise TypeError('Unexpected keyword argument passed to optimizer: ' + str(kwrd))
    return kwargs
