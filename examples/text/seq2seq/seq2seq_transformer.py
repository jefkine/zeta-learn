# -*- coding: utf-8 -*-

import numpy as np

from ztlearn.utils import *
from ztlearn import backend as B
from ztlearn.dl.models import Transformer
from ztlearn.optimizers import register_opt

# an encoder-decoder Transformer (Vaswani et al., 2017) trained to sort six digits

B.seed(1)

start_token = 10 # the first input of the decoder; the digits are the tokens 0 to 9
source      = np.random.RandomState(1).randint(0, 10, (20000, 6))
target      = np.sort(source, axis = 1)
# another task, the source reversed:    target = source[:, ::-1]

# the decoder input is the target shifted right by one, after the start token
train_data, train_label = seq2seq_pairs(source[:18000], target[:18000], start_token)
test_data,  test_label  = seq2seq_pairs(source[18000:], target[18000:], start_token)

# optimizer definition
opt = register_opt(optimizer_name = 'adam', lr = 0.0003)

# model definition
# arguments: source_vocab, target_vocab, source_length, target_length, embedding_dim, num_layers, num_heads
model = Transformer(10, 11, 6, 6, 64, 2, 4)
# sinusoidal positions instead of learned ones:    Transformer(10, 11, 6, 6, 64, 2, 4, positional = 'sinusoidal')
# sources of different lengths, padded on the right with one more token (11 and 12 tokens in the vocabularies):
#   Transformer(11, 13, 6, 7, 64, 2, 4, pad_token = 10)        the source mask and the masked loss are set up inside
#   seq2seq_pairs(source, target, start_token, pad_token = 10) the labels of padded positions are ignored
#   model.translate(source, start_token, end_token = 11)       a row stops after its end token
model.compile(optimizer = opt)

model.summary('seq2seq transformer')

model_epochs = 4
fit_stats = model.fit(train_data,
                      train_label,
                      batch_size      = 32,
                      epochs          = model_epochs,
                      validation_data = (test_data, test_label))

# the loss is summed over the six target positions: divide by six for the loss per token
for epoch in range(model_epochs):
    print('epoch {}/{}: train loss/token {:.4f} | valid loss/token {:.4f}'.format(
          epoch + 1, model_epochs, fit_stats['train_loss'][epoch] / 6, fit_stats['valid_loss'][epoch] / 6))

# write the target of each held-out source one token at a time, always taking the most likely token
predictions = model.translate(test_data[:, :6], start_token)
print('valid exact match {:.4f}'.format(np.mean(np.all(predictions == test_label, axis = 1))))

for index in range(5):
    print('{} -> {} ({})'.format(''.join(map(str, test_data[index, :6])), ''.join(map(str, predictions[index])), ''.join(map(str, test_label[index]))))

plot_metric('loss', model_epochs, fit_stats['train_loss'], fit_stats['valid_loss'], model_name = model.model_name)
