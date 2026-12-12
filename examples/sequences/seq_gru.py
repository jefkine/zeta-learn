# -*- coding: utf-8 -*-

from ztlearn.utils import *
from ztlearn.dl.layers import GRU, Activation
from ztlearn.dl.models import Sequential
from ztlearn.optimizers import register_opt

x, y, seq_len = gen_mult_sequence_xtyt(1000, 10, 10)
train_data, test_data, train_label, test_label = train_test_split(x, y, test_size = 0.4)

# plot samples of training data
print_seq_samples(train_data, train_label)

# optimizer definition
opt = register_opt(optimizer_name = 'rmsprop', momentum = 0.01, lr = 0.01)
# opt = register_opt(optimizer_name = 'adadelta', momentum = 0.01, lr = 1)

# model definition
model = Sequential()
model.add(GRU(10, input_shape = (10, seq_len)))
model.add(Activation('softmax')) # class probabilities for the categorical cross entropy
model.compile(loss = 'categorical_crossentropy', optimizer = opt)

model.summary('seq gru')

model_epochs = 200
fit_stats = model.fit(train_data,
                      train_label,
                      batch_size      = 100,
                      epochs          = model_epochs,
                      validation_data = (test_data, test_label))

print_seq_results(model.predict(test_data,(0, 2, 1)), test_label, test_data, unhot_axis = 2)

plot_metric('loss', model_epochs, fit_stats['train_loss'], fit_stats['valid_loss'], model_name = model.model_name)
plot_metric('accuracy', model_epochs, fit_stats['train_acc'], fit_stats['valid_acc'], model_name = model.model_name)
