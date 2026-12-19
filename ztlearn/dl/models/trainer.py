# -*- coding: utf-8 -*-

from ztlearn import backend as B
from ztlearn.differentiation import get_engine

from ztlearn.utils import LogIfBusy
from ztlearn.utils import computebar
from ztlearn.utils import minibatches
from ztlearn.utils import num_batches


class Trainer:

    loss      = 'categorical_crossentropy' # name of the objective, set by compile
    objective = None                       # ObjectiveFunction, built once by compile
    optimizer = None                       # Optimizer, resolved once by compile

    def __init__(self):
        self.loss = 'categorical_crossentropy'

    def require_compiled(self, method_name):
        if self.objective is None or self.optimizer is None:
            raise RuntimeError('{} called before compile: call compile(loss, optimizer) first'.format(method_name))

    @staticmethod
    def check_quiet(verbose, log):
        if not isinstance(log, bool):
            raise ValueError('log must be True or False, got {!r}'.format(log))
        if verbose and not log:
            raise ValueError('verbose = True contradicts log = False: log = False prints nothing')

    @LogIfBusy
    def fit(self,
                  train_data,
                  train_label,
                  batch_size,
                  epochs,
                  validation_data = (),
                  shuffle_data    = True,
                  verbose         = False,
                  log             = True):

        """ train for `epochs` epochs and return the loss and accuracy statistics.

            log: True (default) prints the START, FINISH and TIMER lines and the progress bar;
            False prints nothing and returns the same statistics. It must be a bool, and
            verbose = True with log = False raises ValueError.
        """
        self.check_quiet(verbose, log)

        fit_stats = {'train_loss': [], 'train_acc': [], 'valid_loss': [], 'valid_acc': []}

        batch_num = 0
        for epoch_idx in range(int(epochs)):
            batch_stats = {'batch_loss': [], 'batch_acc': []}

            for train_batch_data, train_batch_label in minibatches(train_data, train_label, batch_size, shuffle_data):
                batch_num += 1
                loss, acc  = self.train_on_batch(train_batch_data,
                                                                   train_batch_label,
                                                                   epoch_num  = epoch_idx,
                                                                   batch_num  = batch_num,
                                                                   batch_size = batch_size)

                batch_stats['batch_loss'].append(loss)
                batch_stats['batch_acc'].append(acc)

                if verbose:
                    print('TRAINING: Epoch-{} loss: {:2.4f} accuracy: {:2.4f}'.format(epoch_idx+1, loss, acc))

            fit_stats['train_loss'].append(B.mean(batch_stats['batch_loss']))
            fit_stats['train_acc'].append(B.mean(batch_stats['batch_acc']))

            if validation_data:
                val_loss, val_acc = self.test_on_batch(validation_data[0], validation_data[1])

                fit_stats['valid_loss'].append(val_loss)
                fit_stats['valid_acc'].append(val_acc)

                if verbose:
                    print('VALIDATION: Epoch-{} loss: {:2.4f} accuracy: {:2.4f}'.format(epoch_idx+1, val_loss, val_acc))

            if not verbose and log:
                computebar(epochs, epoch_idx)

        return fit_stats

    def train_on_batch(self,
                              train_batch_data,
                              train_batch_label,
                              epoch_num  = 0,
                              batch_num  = 0,
                              batch_size = 1):

        self.require_compiled('train_on_batch')

        train_batch_data  = B.asarray(train_batch_data,  dtype = B.floatx())
        train_batch_label = B.asarray(train_batch_label, dtype = self.objective.label_dtype or B.floatx())

        engine = get_engine()
        try:
            loss, acc = engine.gradients(self, self.objective, train_batch_data, train_batch_label)
            self.optimizer.step(self.parameters(), epoch_num)
        finally:
            for parameter in self.parameters():
                parameter.grad = None
            engine.release(self)

        return loss, acc

    def test_on_batch(self,
                            test_batch_data,
                            test_batch_label,
                            train_mode = False):

        self.require_compiled('test_on_batch')

        test_batch_data  = B.asarray(test_batch_data,  dtype = B.floatx())
        test_batch_label = B.asarray(test_batch_label, dtype = self.objective.label_dtype or B.floatx())

        predictions = self.forward(test_batch_data, training = train_mode)

        loss = float(B.mean(self.objective.forward(predictions, test_batch_label)))
        acc  = float(self.objective.accuracy(predictions, test_batch_label))

        return loss, acc

    @LogIfBusy
    def evaluate(self,
                       test_data,
                       test_label,
                       batch_size   = 128,
                       shuffle_data = True,
                       verbose      = False,
                       log          = True):

        """ evaluate the model on batches of the test data and return the loss and accuracy statistics.

            log: True (default) prints the START, FINISH and TIMER lines and the progress bar;
            False prints nothing and returns the same statistics. It must be a bool, and
            verbose = True with log = False raises ValueError.
        """
        self.check_quiet(verbose, log)

        eval_stats = {'valid_batches' : num_batches(len(test_data), batch_size), 'valid_loss': [], 'valid_acc': []}

        for idx, (test_batch_data, test_batch_label) in enumerate(minibatches(test_data, test_label, batch_size, shuffle_data)):
            loss, acc = self.test_on_batch(test_batch_data, test_batch_label)

            eval_stats['valid_loss'].append(loss)
            eval_stats['valid_acc'].append(acc)

            if verbose:
                print('VALIDATION: Batch-{} loss: {:2.4f} accuracy: {:2.4f}'.format(idx+1, loss, acc))
            elif log:
                computebar(eval_stats['valid_batches'], idx)

        return eval_stats

    def predict(self, sample_input, train_mode = False):
        sample_input = B.asarray(sample_input, dtype = B.floatx())

        return self.forward(sample_input, training = train_mode)
