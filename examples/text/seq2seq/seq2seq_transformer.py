# -*- coding: utf-8 -*-

import sys
import math
import argparse

import numpy as np

from ztlearn import backend as B
from ztlearn.dl.models import Transformer
from ztlearn.optimizers import register_opt
from ztlearn.utils import seq2seq_pairs

# An encoder-decoder Transformer on a generated sequence-to-sequence task over digit tokens. Run it from this directory:
#   python seq2seq_transformer.py [options]        (python seq2seq_transformer.py --help lists them)
# No dataset file is needed and nothing is written.

parser = argparse.ArgumentParser(description = 'Train an encoder-decoder Transformer to sort, reverse or add digit sequences')
parser.add_argument('--task',       default = 'sort', choices = ['sort', 'reverse', 'add'],
                    help = 'sort: the source digits in ascending order; reverse: the source reversed; add: source a+b, target the sum with one more digit '
                           '(leading zeros kept). add needs many more epochs than sort and reverse')
parser.add_argument('--digits',     type = int,   default = None,    help = 'digits in the source (sort, reverse; default 6) or in each of the two numbers (add; default 3)')
parser.add_argument('--min-digits', type = int,   default = None,    help = 'sort, reverse: the shortest source, so that sources have from --min-digits to --digits digits (default: --digits, all the same length). '
                                                                         'Shorter sources are padded on the right, the model is built with a pad token, trained with the masked loss and decodes with an end token')
parser.add_argument('--samples',    type = int,   default = 20000,   help = 'number of generated samples; 10 percent are held out')
parser.add_argument('--embedding',  type = int,   default = 64,      help = 'embedding_dim')
parser.add_argument('--layers',     type = int,   default = 2,       help = 'num_layers (encoder blocks and decoder blocks)')
parser.add_argument('--heads',      type = int,   default = 4,       help = 'num_heads')
parser.add_argument('--epochs',     type = int,   default = 4,       help = 'training epochs')
parser.add_argument('--batch-size', type = int,   default = 32,      help = 'batch size (default 32)')
parser.add_argument('--lr',         type = float, default = 0.0003,  help = 'Adam learning rate (default 0.0003)')
parser.add_argument('--positional', default = 'learned', choices = ['learned', 'sinusoidal'], help = 'how the model knows the position of a token')
parser.add_argument('--show',       type = int,   default = 5,       help = 'number of held-out examples printed at the end (source -> output (target))')
parser.add_argument('--seed',       type = int,   default = 1,       help = 'seed of the backend generator and of the data')
args = parser.parse_args()

# step 1: check the options
if args.digits is None:
    args.digits = 3 if args.task == 'add' else 6

for name, value, minimum in (('--digits', args.digits, 1), ('--embedding', args.embedding, 1), ('--layers', args.layers, 1), ('--heads', args.heads, 1),
                             ('--epochs', args.epochs, 1), ('--batch-size', args.batch_size, 1), ('--samples', args.samples, 10), ('--show', args.show, 0)):
    if value < minimum:
        sys.exit('error: {} must be at least {}, got {}'.format(name, minimum, value))

if args.min_digits is None:
    args.min_digits = args.digits

if args.min_digits < 1 or args.min_digits > args.digits:
    sys.exit('error: --min-digits must be from 1 to --digits ({}), got {}'.format(args.digits, args.min_digits))

if args.task == 'add' and args.min_digits < args.digits:
    sys.exit('error: --min-digits below --digits is available for the tasks sort and reverse only')

mixed = args.min_digits < args.digits

if args.embedding % args.heads != 0:
    sys.exit('error: --heads ({}) must divide --embedding ({})'.format(args.heads, args.embedding))

if not math.isfinite(args.lr) or args.lr <= 0:
    sys.exit('error: --lr must be a finite number above 0, got {}'.format(args.lr))

# step 2: generate the samples. Tokens are the digits 0..9; the target has its own vocabulary of the ten digits and
# one more token, START (10), which is the first input of the decoder. With sources of mixed lengths the pad token PAD (10)
# fills the sources and the targets on the right, the targets also hold the end token END (11) after the last digit, and START is 12
PAD   = 10
END   = 11
START = 12 if mixed else 10
rng   = np.random.RandomState(args.seed)

if mixed:
    source  = rng.randint(0, 10, (args.samples, args.digits))
    lengths = rng.randint(args.min_digits, args.digits + 1, args.samples)
    real    = np.arange(args.digits)[np.newaxis, :] < lengths[:, np.newaxis]
    source  = np.where(real, source, PAD)

    target = np.full((args.samples, args.digits + 1), PAD, dtype = np.int64)
    if args.task == 'sort':
        target[:, :args.digits] = np.sort(source, axis = 1) # the pad token is above every digit, so it stays at the end
    else:
        reversed_index = np.clip(lengths[:, np.newaxis] - 1 - np.arange(args.digits)[np.newaxis, :], 0, args.digits - 1)
        target[:, :args.digits] = np.where(real, np.take_along_axis(source, reversed_index, axis = 1), PAD)

    target[np.arange(args.samples), lengths] = END
elif args.task == 'add':
    first  = rng.randint(0, 10, (args.samples, args.digits))
    second = rng.randint(0, 10, (args.samples, args.digits))
    source = np.concatenate([first, second], axis = 1)
    target = np.zeros((args.samples, args.digits + 1), dtype = np.int64)
    carry  = np.zeros(args.samples, dtype = np.int64)
    for place in reversed(range(args.digits)): # school addition, from the last digit
        column = first[:, place] + second[:, place] + carry
        target[:, place + 1] = column % 10
        carry  = column // 10
    target[:, 0] = carry
else:
    source = rng.randint(0, 10, (args.samples, args.digits))
    target = np.sort(source, axis = 1) if args.task == 'sort' else source[:, ::-1]

# step 3: 90 percent of the samples train, 10 percent are held out. seq2seq_pairs shifts the target right by one
# and puts START in front, so that the decoder predicts target[:, t] from START and target[:, :t]
valid_count = args.samples // 10
train_count = args.samples - valid_count

train_x, train_y = seq2seq_pairs(source[:train_count], target[:train_count], START, pad_token = PAD if mixed else None)
valid_x, valid_y = seq2seq_pairs(source[train_count:], target[train_count:], START, pad_token = PAD if mixed else None)

source_length = source.shape[1]
target_length = target.shape[1]

# step 4: seed the backend generator, build the model and compile it with Adam
B.seed(args.seed)

try:
    if mixed:
        model = Transformer(11, 13, source_length, target_length, args.embedding, args.layers, args.heads, positional = args.positional, pad_token = PAD)
    else:
        model = Transformer(10, 11, source_length, target_length, args.embedding, args.layers, args.heads, positional = args.positional)
except ValueError as error:
    sys.exit('error: {}'.format(error))

model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = args.lr))

num_parameters = sum(B.size(parameter.value) for parameter in model.parameters())

print('seq2seq transformer: task={} source_length={} target_length={} train={} valid={} parameters={}'.format(
      args.task, source_length, target_length, train_count, valid_count, num_parameters))

# step 5: train one epoch at a time. The loss is summed over the target positions, so dividing by their number gives the
# loss per token (with padded targets, by the mean number of real positions of a sample). The exact match is the fraction of held-out sources whose greedy translation equals the target in every position
valid_source = valid_x[:, :source_length]

train_tokens = float(np.mean(np.sum(train_y >= 0, axis = 1))) if mixed else target_length
valid_tokens = float(np.mean(np.sum(valid_y >= 0, axis = 1))) if mixed else target_length

for epoch in range(args.epochs):
    if mixed: # sources of mixed lengths train less steadily at a constant learning rate: halving it each epoch keeps the last epochs steady
        model.optimizer.lr = args.lr * 0.5 ** epoch

    fit_stats = model.fit(train_x,
                          train_y,
                          batch_size      = args.batch_size,
                          epochs          = 1,
                          validation_data = (valid_x, valid_y),
                          log             = False)

    train_loss  = float(fit_stats['train_loss'][0]) / train_tokens
    valid_loss  = float(fit_stats['valid_loss'][0]) / valid_tokens
    if mixed:
        translated  = model.translate(valid_source, START, end_token = END)
        valid_target = target[train_count:]
    else:
        translated  = model.translate(valid_source, START)
        valid_target = valid_y

    exact_match = float(np.mean(np.all(translated == valid_target, axis = 1)))

    print('epoch {}/{}: train loss/token {:.4f} | valid loss/token {:.4f} | valid exact match {:.4f}'.format(
          epoch + 1, args.epochs, train_loss, valid_loss, exact_match))

# step 6: show some held-out examples as source -> output (target)
def text(tokens):
    digits = []
    for token in tokens:
        if mixed and int(token) > 9: # the pad token or the end token: the sequence is over
            break

        digits.append(str(int(token)))

    return ''.join(digits)

for index in range(min(args.show, valid_count)):
    row = text(valid_source[index])
    if args.task == 'add':
        row = '{}+{}'.format(row[:args.digits], row[args.digits:])

    print('{} -> {} ({})'.format(row, text(translated[index]), text(valid_target[index])))
