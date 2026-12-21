# -*- coding: utf-8 -*-

import numpy as np

from ztlearn.utils import *
from ztlearn import backend as B
from ztlearn.optimizers import register_opt
from ztlearn.dl.models import Sequential, Seq2Seq, translate
from ztlearn.dl.layers import AddNorm, CrossAttention, MultiHeadAttention
from ztlearn.dl.layers import Dense, Embedding, FeedForward, PositionalEncoding

# the encoder-decoder transformer of Vaswani et al. (2017), figure 1, one add line per box, trained to sort six digits

B.seed(1)

start_token = 10 # the first input of the decoder; the digits are the tokens 0 to 9
source      = np.random.RandomState(1).randint(0, 10, (20000, 6))
target      = np.sort(source, axis = 1)

# the decoder input is the target shifted right by one, after the start token
train_data, train_label = seq2seq_pairs(source[:18000], target[:18000], start_token)
test_data,  test_label  = seq2seq_pairs(source[18000:], target[18000:], start_token)

# optimizer definition: the learning rate is multiplied by 0.7 after each epoch
opt = register_opt(optimizer_name = 'adam', lr = 0.0005, decay_func = 'exponential_decay', decay_rate = 0.7)

# model definition
# the encoder (the left column of the figure)
encoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'encoder_')
encoder.add(Embedding(10, 64, input_length = 6))                 # input embedding
encoder.add(PositionalEncoding())                                # positional encoding
encoder.add(AddNorm(MultiHeadAttention(4)))                      # multi-head attention, add & norm
encoder.add(AddNorm(FeedForward(256)))                           # feed forward, add & norm
encoder.add(AddNorm(MultiHeadAttention(4)))
encoder.add(AddNorm(FeedForward(256)))

# the decoder (the right column), which reads the output of the encoder
decoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'decoder_', context = encoder)
decoder.add(Embedding(11, 64, input_length = 6))                 # output embedding
decoder.add(PositionalEncoding())                                # positional encoding
decoder.add(AddNorm(MultiHeadAttention(4, causal = True)))       # masked multi-head attention, add & norm
decoder.add(AddNorm(CrossAttention(4)))                          # multi-head attention over the encoder output, add & norm
decoder.add(AddNorm(FeedForward(256)))                           # feed forward, add & norm
decoder.add(AddNorm(MultiHeadAttention(4, causal = True)))
decoder.add(AddNorm(CrossAttention(4)))
decoder.add(AddNorm(FeedForward(256)))
decoder.add(Dense(11))                                           # linear (the softmax is in the loss)

# other possibilities, by editing the lines above:
#   dropout inside a box:      AddNorm(MultiHeadAttention(4), dropout = 0.1)
#   a whole pre-norm block:    encoder.add(TransformerBlock(4))    decoder.add(DecoderBlock(4))
#                              (add TransformerBlock and DecoderBlock to the imports from ztlearn.dl.layers)

model = Seq2Seq(encoder, decoder)
model.compile(loss = 'sparse_categorical_crossentropy', optimizer = opt)

model.summary('seq2seq layers')

model_epochs = 6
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
predictions = translate(model, test_data[:, :6], start_token)
print('valid exact match {:.4f}'.format(np.mean(np.all(predictions == test_label, axis = 1))))

for index in range(5):
    print('{} -> {} ({})'.format(''.join(map(str, test_data[index, :6])), ''.join(map(str, predictions[index])), ''.join(map(str, test_label[index]))))

plot_metric('loss', model_epochs, fit_stats['train_loss'], fit_stats['valid_loss'], model_name = model.model_name)
