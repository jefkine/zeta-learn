# -*- coding: utf-8 -*-

import sys
import math
import argparse

import numpy as np

from ztlearn import backend as B
from ztlearn.dl.models import Sequential
from ztlearn.dl.models import Seq2Seq
from ztlearn.dl.models import translate
from ztlearn.dl.layers import Dense
from ztlearn.dl.layers import AddNorm
from ztlearn.dl.layers import Embedding
from ztlearn.dl.layers import FeedForward
from ztlearn.dl.layers import CrossAttention
from ztlearn.dl.layers import PositionalEncoding
from ztlearn.dl.layers import MultiHeadAttention
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs

# The encoder-decoder transformer of "Attention Is All You Need" (figure 1) written line by line: one model.add(...) for each box of the figure,
# on the task of sorting digit sequences. Run it from this directory:
#   python seq2seq_layers.py [options]        (python seq2seq_layers.py --help lists them)
# No dataset file is needed and nothing is written.

parser = argparse.ArgumentParser(description = 'Build the encoder-decoder transformer layer by layer and train it to sort digit sequences')
parser.add_argument('--digits',     type = int,   default = 6,       help = 'digits in the source')
parser.add_argument('--samples',    type = int,   default = 20000,   help = 'number of generated samples; 10 percent are held out')
parser.add_argument('--embedding',  type = int,   default = 64,      help = 'size of the embedding (the model dimension)')
parser.add_argument('--layers',     type = int,   default = 2,       help = 'blocks in the encoder and in the decoder (N x in the figure)')
parser.add_argument('--heads',      type = int,   default = 4,       help = 'attention heads')
parser.add_argument('--epochs',     type = int,   default = 6,       help = 'training epochs')
parser.add_argument('--batch-size', type = int,   default = 32,      help = 'batch size (default 32)')
parser.add_argument('--lr',         type = float, default = 0.0005,  help = 'Adam learning rate of the first epoch; it is multiplied by 0.7 after each epoch (default 0.0005)')
parser.add_argument('--show',       type = int,   default = 5,       help = 'number of held-out examples printed at the end (source -> output (target))')
parser.add_argument('--seed',       type = int,   default = 1,       help = 'seed of the backend generator and of the data')
args = parser.parse_args()

# step 1: check the options
for name, value, minimum in (('--digits', args.digits, 1), ('--embedding', args.embedding, 1), ('--layers', args.layers, 1), ('--heads', args.heads, 1),
                             ('--epochs', args.epochs, 1), ('--batch-size', args.batch_size, 1), ('--samples', args.samples, 10), ('--show', args.show, 0)):
    if value < minimum:
        sys.exit('error: {} must be at least {}, got {}'.format(name, minimum, value))

if args.embedding % args.heads != 0:
    sys.exit('error: --heads ({}) must divide --embedding ({})'.format(args.heads, args.embedding))

if not math.isfinite(args.lr) or args.lr <= 0:
    sys.exit('error: --lr must be a finite number above 0, got {}'.format(args.lr))

# step 2: generate the samples. Tokens are the digits 0..9; the target has its own vocabulary of the ten digits and one more
# token, START (10), which is the first input of the decoder. The target is the source in ascending order.
START  = 10
rng    = np.random.RandomState(args.seed)
source = rng.randint(0, 10, (args.samples, args.digits))
target = np.sort(source, axis = 1)

# step 3: 90 percent of the samples train, 10 percent are held out. seq2seq_pairs shifts the target right by one and puts START in
# front, so that the decoder predicts target[:, t] from START and target[:, :t]
valid_count = args.samples // 10
train_count = args.samples - valid_count

train_x, train_y = seq2seq_pairs(source[:train_count], target[:train_count], START)
valid_x, valid_y = seq2seq_pairs(source[train_count:], target[train_count:], START)

# step 4: seed the backend generator and build the model, one line for each box of the figure
B.seed(args.seed)

try:
    encoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'encoder_')
    encoder.add(Embedding(10, args.embedding, input_length = args.digits))        # Input Embedding
    encoder.add(PositionalEncoding())                                             # Positional Encoding
    for _ in range(args.layers):                                                  # N x
        encoder.add(AddNorm(MultiHeadAttention(args.heads)))                      # Multi-Head Attention, Add & Norm
        encoder.add(AddNorm(FeedForward(4 * args.embedding)))                     # Feed Forward, Add & Norm

    decoder = Sequential(init_method = 'glorot_uniform', layer_prefix = 'decoder_', context = encoder)
    decoder.add(Embedding(11, args.embedding, input_length = args.digits))        # Output Embedding
    decoder.add(PositionalEncoding())                                             # Positional Encoding
    for _ in range(args.layers):                                                  # N x
        decoder.add(AddNorm(MultiHeadAttention(args.heads, causal = True)))       # Masked Multi-Head Attention, Add & Norm
        decoder.add(AddNorm(CrossAttention(args.heads)))                          # Multi-Head Attention over the encoder output, Add & Norm
        decoder.add(AddNorm(FeedForward(4 * args.embedding)))                     # Feed Forward, Add & Norm
    decoder.add(Dense(11))                                                        # Linear (the softmax is in the loss)

    model = Seq2Seq(encoder, decoder)
except ValueError as error:
    sys.exit('error: {}'.format(error))

model.compile(loss = 'sparse_categorical_crossentropy', optimizer = register_opt(optimizer_name = 'adam', lr = args.lr))

num_parameters = sum(B.size(parameter.value) for parameter in model.parameters())

print('seq2seq layers: source_length={} target_length={} train={} valid={} parameters={}'.format(
      args.digits, args.digits, train_count, valid_count, num_parameters))

# step 5: train one epoch at a time. The loss is summed over the target positions, so dividing by their number gives the loss per token.
# The learning rate is multiplied by 0.7 after each epoch: at a constant rate this post-norm model sometimes collapses for an epoch.
# The exact match is the fraction of held-out sources whose greedy translation equals the target in every position
valid_source = valid_x[:, :args.digits]

for epoch in range(args.epochs):
    model.optimizer.lr = args.lr * 0.7 ** epoch

    fit_stats = model.fit(train_x,
                          train_y,
                          batch_size      = args.batch_size,
                          epochs          = 1,
                          validation_data = (valid_x, valid_y),
                          log             = False)

    train_loss  = float(fit_stats['train_loss'][0]) / args.digits
    valid_loss  = float(fit_stats['valid_loss'][0]) / args.digits
    translated  = translate(model, valid_source, START)
    exact_match = float(np.mean(np.all(translated == valid_y, axis = 1)))

    print('epoch {}/{}: train loss/token {:.4f} | valid loss/token {:.4f} | valid exact match {:.4f}'.format(
          epoch + 1, args.epochs, train_loss, valid_loss, exact_match))

# step 6: show some held-out examples as source -> output (target)
def text(tokens):
    return ''.join(str(int(token)) for token in tokens)

for index in range(min(args.show, valid_count)):
    print('{} -> {} ({})'.format(text(valid_source[index]), text(translated[index]), text(valid_y[index])))
