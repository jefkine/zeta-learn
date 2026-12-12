# -*- coding: utf-8 -*-

import math


class Decay(object):

    def __init__(self, lr, decay, epoch, min_lr, max_lr):
        self.lr     = lr
        self.decay  = decay
        self.epoch  = epoch
        self.min_lr = min_lr
        self.max_lr = max_lr

    def scale(self, epoch):
        """ the factor applied to the base learning rate at the given epoch """
        raise NotImplementedError

    def value(self, epoch):
        """ the learning rate at the given epoch; the base learning rate is not changed """
        return float(min(max(self.lr * self.scale(epoch), self.min_lr), self.max_lr))

    @property
    def decompose(self):
        return self.value(self.epoch)

    @property
    def clip_lr(self):
        return float(min(max(self.lr, self.min_lr), self.max_lr))

    @property
    def decay_name(self):
        return self.__class__.__name__


class InverseTimeDecay(Decay):

    def __init__(self, lr, decay, epoch, min_lr, max_lr, step_size):
        super(InverseTimeDecay, self).__init__(lr, decay, epoch, min_lr, max_lr)

    def scale(self, epoch):
        return 1. / (1 + self.decay * epoch)


class StepDecay(Decay):
    """ decay the learning rate every after step_size steps """

    def __init__(self, lr, decay, epoch, min_lr, max_lr, step_size):
        super(StepDecay, self).__init__(lr, decay, epoch, min_lr, max_lr)
        self.step_size = step_size

    def scale(self, epoch):
        return float(self.decay) ** ((1 + epoch) // self.step_size)


class ExponetialDecay(Decay):

    def __init__(self, lr, decay, epoch, min_lr, max_lr, step_size):
        super(ExponetialDecay, self).__init__(lr, decay, epoch, min_lr, max_lr)

    def scale(self, epoch):
        return float(self.decay) ** epoch


class NaturalExponentialDecay(Decay):

    def __init__(self, lr, decay, epoch, min_lr, max_lr, step_size):
        super(NaturalExponentialDecay, self).__init__(lr, decay, epoch, min_lr, max_lr)

    def scale(self, epoch):
        return math.exp(-self.decay * epoch)


class DecayFunction:

    _functions = {
        'step'                      : StepDecay,
        'step_decay'                : StepDecay,
        'exponential'               : ExponetialDecay,
        'exponential_decay'         : ExponetialDecay,
        'inverse'                   : InverseTimeDecay,
        'inverse_time_decay'        : InverseTimeDecay,        
        'nat_exponential'           : NaturalExponentialDecay,
        'natural_exponential_decay' : NaturalExponentialDecay
    }

    def __init__(self,
                       lr        = 0.001,
                       name      = 'inverse',
                       decay     = 1e-6,
                       epoch     = 1,
                       min_lr    = 0.,
                       max_lr    = float('inf'),
                       step_size = 10.0):

        if name not in self._functions.keys():
            raise Exception('Decay function must be either one of the following: {}.'.format(', '.join(self._functions.keys())))
        self.decay_func = self._functions[name](lr, decay, epoch, min_lr, max_lr, step_size)

    @property
    def name(self):
        return self.decay_func.decay_name

    @property
    def decompose(self):
        return self.decay_func.decompose

    def value(self, epoch):
        """ the learning rate at the given epoch, so one object serves every epoch """
        return self.decay_func.value(epoch)
