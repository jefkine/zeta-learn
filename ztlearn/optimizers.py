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

        step_size = self.step_size if hasattr(self, 'step_size') and isinstance(self.step_size, numbers.Integral) else None
        settings  = (self.lr, self.decay_func, self.decay_rate, self.min_lr, self.max_lr, step_size)

        # the decay object is built once and rebuilt only when one of its settings changes
        if getattr(self, '_decay_settings', None) != settings:
            arguments = {'lr': self.lr, 'name': self.decay_func, 'decay': self.decay_rate, 'min_lr': self.min_lr, 'max_lr': self.max_lr}
            if step_size is not None:
                arguments['step_size'] = step_size
            self._decay          = decayer(**arguments)
            self._decay_settings = settings

        return float(self._decay.value(current_epoch))

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        """
        The update of one parameter. Changes ``value`` and the arrays of ``state`` in place
        (through the backend's in-place-or-return functions) and returns the new value. ``scratch``
        is a list of work arrays shaped like ``value``; ``grad`` is only read.
        """
        raise NotImplementedError

    # state arrays (named, zero at the start) and the number of work arrays each optimizer needs
    state_names  = ()
    num_scratch  = 0

    def step(self, parameters, epoch_num = 0):
        """
        Update every parameter that is trainable and has a gradient. State and step count are
        kept per parameter name; skipped parameters keep both. ``p.grad`` is left as it is and
        no reference to it is kept. On the numpy backend the value and the state are written in
        place. Raises ValueError, before anything is updated, for duplicate names or a gradient
        whose shape differs from the value's.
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

        lr = self.get_learning_rate(epoch_num)
        for p in parameters:
            if not p.trainable or p.grad is None:
                continue

            value  = B.asarray(p.value)
            record = self.parameter_states.get(p.name)
            if record is None or len(record['scratch']) != self.num_scratch or any(B.shape(a) != B.shape(value) or B.dtype(a) != B.dtype(value) for a in list(record['state'].values()) + record['scratch']):
                record = {'t'       : 0 if record is None else record['t'],
                          'state'   : {name: B.zeros_like(value) for name in self.state_names},
                          'scratch' : [B.zeros_like(value) for _ in range(self.num_scratch)]}
                self.parameter_states[p.name] = record

            record['t'] = record['t'] + 1
            p.value = self.update_rule(value, B.asarray(p.grad), record['state'], record['scratch'], record['t'], lr)

    def state_dict(self):
        """ copies, as numpy arrays, of the per-parameter state and step counts: {'optimizer': name, 'parameters': {...}} """

        parameters = {}
        for name, record in self.parameter_states.items():
            parameters[name] = {'t'    : int(record['t']),
                                'state': {key: B.to_numpy(B.copy(array)) for key, array in record['state'].items()}}

        return {'optimizer': self.optimization_name, 'parameters': parameters}

    def check_state_dict(self, state):
        """ raise ValueError when state is not a state_dict of this optimizer class; changes nothing """

        if not isinstance(state, dict) or 'optimizer' not in state or not isinstance(state.get('parameters'), dict):
            raise ValueError("optimizer state must be a dict with the keys 'optimizer' and 'parameters'")

        if state['optimizer'] != self.optimization_name:
            raise ValueError('optimizer state is of {!r} but this optimizer is {!r}'.format(state['optimizer'], self.optimization_name))

        for name, entry in state['parameters'].items():
            if not isinstance(entry, dict) or 't' not in entry or not isinstance(entry.get('state'), dict):
                raise ValueError("optimizer state of {!r} must be a dict with the keys 't' and 'state'".format(name))

            t = entry['t']
            if isinstance(t, bool) or not isinstance(t, numbers.Integral) or t < 0:
                raise ValueError('optimizer state of {!r}: t must be an int >= 0, got {!r}'.format(name, t))

            if set(entry['state']) != set(self.state_names):
                raise ValueError('optimizer state of {!r}: state names are {}, expected {}'.format(
                                  name, sorted(entry['state']), sorted(self.state_names)))

    def load_state_dict(self, state):
        """
        Replace all per-parameter state and step counts with copies of those in state (a state_dict
        of the same optimizer class). Raises ValueError, changing nothing, when state does not fit.
        Hyperparameters are not touched.
        """

        self.check_state_dict(state)

        loaded = {}
        for name, entry in state['parameters'].items():
            arrays = {key: B.copy(B.asarray(array)) for key, array in entry['state'].items()}
            first  = next(iter(arrays.values()), None)

            # work arrays are shaped like the state; an optimizer without state gets them on its next step
            loaded[name] = {'t'      : int(entry['t']),
                            'state'  : arrays,
                            'scratch': [B.zeros_like(first) for _ in range(self.num_scratch)] if first is not None else []}

        self.parameter_states = loaded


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

    num_scratch = 1

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s = B.multiply_into(scratch[0], grad, lr)

        return B.isub(value, s)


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

    state_names = ('velocity',)
    num_scratch = 1

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s = B.multiply_into(scratch[0], grad, lr)

        state['velocity'] = B.imul(state['velocity'], self.momentum)
        state['velocity'] = B.isub(state['velocity'], s)

        return B.iadd(value, state['velocity'])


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

    state_names = ('m', 'v')
    num_scratch = 2

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s, s2 = scratch

        state['m'] = B.imul(state['m'], self.beta1)
        state['m'] = B.iaddscaled(state['m'], grad, 1 - self.beta1, s)

        state['v'] = B.imul(state['v'], self.beta2)
        s          = B.square_into(s, grad)
        s          = B.imul(s, 1 - self.beta2)
        state['v'] = B.iadd(state['v'], s)

        s2 = B.divide_into(s2, state['v'], 1 - (self.beta2 ** step_count))
        s2 = B.sqrt_into(s2, s2)
        s2 = B.iadd(s2, self.epsilon)

        s  = B.multiply_into(s, state['m'], lr / (1 - (self.beta1 ** step_count)))
        s  = B.idiv(s, s2)

        return B.isub(value, s)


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

    state_names = ('m', 'u')
    num_scratch = 1

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s = scratch[0]

        state['m'] = B.imul(state['m'], self.beta1)
        state['m'] = B.iaddscaled(state['m'], grad, 1 - self.beta1, s)

        state['u'] = B.imul(state['u'], self.beta2)
        s          = B.abs_into(s, grad)
        state['u'] = B.maximum_into(state['u'], state['u'], s)

        s = B.add_into(s, state['u'], self.epsilon)
        s = B.divide_into(s, state['m'], s)
        s = B.imul(s, lr / (1 - (self.beta1 ** step_count)))

        return B.isub(value, s)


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

    state_names = ('cache',)
    num_scratch = 1

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s = B.square_into(scratch[0], grad)

        state['cache'] = B.iadd(state['cache'], s)

        s = B.sqrt_into(s, state['cache'])
        s = B.iadd(s, self.epsilon)
        s = B.divide_into(s, grad, s)
        s = B.imul(s, lr)

        return B.isub(value, s)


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

    state_names = ('cache', 'delta')
    num_scratch = 2

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s, s2 = scratch

        state['cache'] = B.imul(state['cache'], self.rho)
        s              = B.square_into(s, grad)
        s              = B.imul(s, 1 - self.rho)
        state['cache'] = B.iadd(state['cache'], s)

        s  = B.add_into(s, state['delta'], self.epsilon)
        s  = B.sqrt_into(s, s)
        s2 = B.add_into(s2, state['cache'], self.epsilon)
        s2 = B.sqrt_into(s2, s2)
        s  = B.idiv(s, s2)
        s  = B.imul(s, grad) # the update

        state['delta'] = B.imul(state['delta'], self.rho)
        s2             = B.square_into(s2, s)
        s2             = B.imul(s2, 1 - self.rho)
        state['delta'] = B.iadd(state['delta'], s2)

        s = B.imul(s, lr)

        return B.isub(value, s)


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

    state_names = ('cache',)
    num_scratch = 1

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s = B.square_into(scratch[0], grad)
        s = B.imul(s, 1 - self.rho)

        state['cache'] = B.imul(state['cache'], self.rho)
        state['cache'] = B.iadd(state['cache'], s)

        s = B.sqrt_into(s, state['cache'])
        s = B.iadd(s, self.epsilon)
        s = B.divide_into(s, grad, s)
        s = B.imul(s, lr)

        return B.isub(value, s)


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

    state_names = ('velocity',)
    num_scratch = 1

    def update_rule(self, value, grad, state, scratch, step_count, lr):
        s = B.multiply_into(scratch[0], state['velocity'], self.momentum)
        value = B.isub(value, s)                                     # value - momentum * previous velocity

        state['velocity'] = B.imul(state['velocity'], self.momentum)
        s                 = B.multiply_into(s, grad, lr)
        state['velocity'] = B.isub(state['velocity'], s)             # momentum * previous velocity - lr * grad

        s = B.multiply_into(s, state['velocity'], 1 + self.momentum)

        return B.iadd(value, s)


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
