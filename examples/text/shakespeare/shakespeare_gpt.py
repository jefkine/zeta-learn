# -*- coding: utf-8 -*-

import sys
import math
import argparse

from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.optimizers import register_opt
from ztlearn.utils import CharTokenizer
from ztlearn.utils import next_token_pairs
from ztlearn.utils import perplexity

# A character-level GPT on Shakespeare. Run it from this directory:
#   python shakespeare_gpt.py [options]        (python shakespeare_gpt.py --help lists them)

parser = argparse.ArgumentParser(description = 'Train a character-level GPT on a text of ztlearn/datasets/text/ and generate text')
parser.add_argument('--text',         default = 'tinyshakespeare.txt', help = 'file name inside ztlearn/datasets/text/')
parser.add_argument('--chars',        type = int,   default = 200000,  help = 'number of leading characters to use (0: all)')
parser.add_argument('--length',       type = int,   default = 64,      help = 'sequence length, also the max_length of the model')
parser.add_argument('--step',         type = int,   default = 8,       help = 'distance between training windows')
parser.add_argument('--embedding',    type = int,   default = 64,      help = 'embedding_dim')
parser.add_argument('--layers',       type = int,   default = 2,       help = 'num_layers')
parser.add_argument('--heads',        type = int,   default = 4,       help = 'num_heads')
parser.add_argument('--dropout',      type = float, default = 0.0,     help = 'dropout')
parser.add_argument('--epochs',       type = int,   default = 5,       help = 'training epochs')
parser.add_argument('--batch-size',   type = int,   default = 32,      help = 'batch size')
parser.add_argument('--lr',           type = float, default = 0.003,   help = 'Adam learning rate')
parser.add_argument('--validation',   type = float, default = 0.1,     help = 'fraction of the characters, from the end, kept for validation')
parser.add_argument('--prompt',       default = 'ROMEO:',              help = 'generation prompt')
parser.add_argument('--generate',     type = int,   default = 300,     help = 'number of characters to generate (0: none)')
parser.add_argument('--temperature',  type = float, default = 0.8,     help = 'sampling temperature')
parser.add_argument('--top-k',        type = int,   default = 20,      help = 'top-k sampling (0: no top-k)')
parser.add_argument('--experts',      type = int,   default = 0,       help = 'experts in the feed-forward part of each block (0: plain blocks)')
parser.add_argument('--expert-top-k', type = int,   default = 0,       help = 'experts kept per position (0: all); needs --experts above 0')
parser.add_argument('--tie-weights',  action = 'store_true',           help = 'use the embedding matrix as the output matrix (weight tying)')
parser.add_argument('--positional',   default = 'learned', choices = ['learned', 'sinusoidal', 'rotary'], help = 'how the model knows the position of a token')
parser.add_argument('--seed',         type = int,   default = 1,       help = 'seed of the backend generator')
args = parser.parse_args()

# step 1: read the text and build the tokenizer: one integer id for each distinct character
if '/' in args.text or '\\' in args.text:
    sys.exit('error: --text must be a file name, not a path: {!r}'.format(args.text))

if args.batch_size < 1:
    sys.exit('error: --batch-size must be at least 1, got {}'.format(args.batch_size))

if args.generate < 0:
    sys.exit('error: --generate must be 0 or more, got {}'.format(args.generate))

if not math.isfinite(args.temperature) or args.temperature < 0:
    sys.exit('error: --temperature must be a finite number of at least 0, got {}'.format(args.temperature))

if args.experts < 0:
    sys.exit('error: --experts must be 0 or more, got {}'.format(args.experts))

if args.expert_top_k < 0:
    sys.exit('error: --expert-top-k must be 0 or more, got {}'.format(args.expert_top_k))

if args.expert_top_k > args.experts:
    sys.exit('error: --expert-top-k ({}) must not be above --experts ({}): there are no more experts to keep'.format(args.expert_top_k, args.experts))

if args.generate > 0 and len(args.prompt) == 0:
    sys.exit('error: --prompt must not be empty when --generate is above 0')

try:
    with open('../../../ztlearn/datasets/text/' + args.text, encoding = 'utf-8') as text_file:
        text = text_file.read()
except OSError as error:
    sys.exit('error: cannot read the text file {!r}: {}'.format(args.text, error.strerror))

if args.chars > 0:
    text = text[:args.chars]

if len(text) == 0:
    sys.exit('error: the text is empty')

tokenizer = CharTokenizer(text)
tokens    = tokenizer.encode(text)

try:
    prompt_tokens = tokenizer.encode(args.prompt)
except ValueError as error:
    sys.exit('error: --prompt: {}'.format(error))

# step 2: the last part of the text is kept for validation, so no validation character is seen in training;
# a training window is `length` tokens and its target is the same window shifted by one token
valid_count  = int(len(tokens) * args.validation)
train_tokens = tokens[:len(tokens) - valid_count]
valid_tokens = tokens[len(tokens) - valid_count:]

if len(train_tokens) < args.length + 1 or len(valid_tokens) < args.length + 1:
    sys.exit('error: the text is too short: {} training and {} validation tokens, and a window needs length + 1 = {}'
             .format(len(train_tokens), len(valid_tokens), args.length + 1))

try:
    train_x, train_y = next_token_pairs(train_tokens, args.length, args.step)
    valid_x, valid_y = next_token_pairs(valid_tokens, args.length, args.length) # validation windows do not overlap
except ValueError as error:
    sys.exit('error: {}'.format(error))

# step 3: seed the backend generator (same seed, same run), build the model and compile it with Adam.
# --experts: a mixture of experts replaces the feed-forward network of each block by several small ones (the experts)
# and a gate that weighs their outputs for each position; --expert-top-k keeps only the k best-scored experts per position.
# --tie-weights: the output layer reuses the transposed embedding matrix instead of having a matrix of its own,
# so the model has fewer parameters; the two uses of the matrix add their gradients.
# --positional: 'learned' and 'sinusoidal' add a position vector to each embedding; 'rotary' adds nothing and instead
# rotates the query and key inside every attention layer by an angle that grows with the position.
B.seed(args.seed)

try:
    model = GPT(tokenizer.vocab_size, args.length, args.embedding, args.layers, args.heads,
                dropout      = args.dropout,
                num_experts  = None if args.experts == 0 else args.experts,
                expert_top_k = None if args.expert_top_k == 0 else args.expert_top_k,
                tie_weights  = args.tie_weights,
                positional   = args.positional)
except ValueError as error:
    sys.exit('error: {}'.format(error))

model.compile(optimizer = register_opt(optimizer_name = 'adam', lr = args.lr))

num_parameters = sum(B.size(parameter.value) for parameter in model.parameters())

print('shakespeare gpt: chars={} vocab={} train_windows={} valid_windows={} parameters={}'.format(len(text),
                                                                                               tokenizer.vocab_size,
                                                                                               len(train_x),
                                                                                               len(valid_x),
                                                                                               num_parameters))

# step 4: train one epoch at a time and print the losses. The objective sums the loss over the tokens of a
# sequence, so dividing by the sequence length gives the loss per token. The perplexity exp(loss per token) is
# the uncertainty of a fair choice among that many characters: 1.0 is a certain guess, vocab_size is a blind one.
for epoch in range(args.epochs):
    fit_stats = model.fit(train_x,
                          train_y,
                          batch_size      = args.batch_size,
                          epochs          = 1,
                          validation_data = (valid_x, valid_y),
                          log             = False)

    train_loss = float(fit_stats['train_loss'][0]) / args.length
    valid_loss = float(fit_stats['valid_loss'][0]) / args.length

    print('epoch {}/{}: train loss/token {:.4f} | valid loss/token {:.4f} | valid perplexity {:.2f}'.format(
          epoch + 1, args.epochs, train_loss, valid_loss, perplexity(fit_stats['valid_loss'][0], args.length)))

# step 5: generate text from the prompt: sample one character at a time from the model's probabilities
if args.generate > 0:
    new_tokens = model.generate(prompt_tokens,
                                args.generate,
                                temperature = args.temperature,
                                top_k       = args.top_k if args.top_k > 0 else None)

    print('--- generated ---')
    print(tokenizer.decode(new_tokens))
    print('--- end ---')
