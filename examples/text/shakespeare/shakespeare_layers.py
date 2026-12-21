# -*- coding: utf-8 -*-

from ztlearn.utils import *
from ztlearn import backend as B
from ztlearn.optimizers import register_opt
from ztlearn.dl.models import Sequential, generate
from ztlearn.dl.layers import AddNorm, MultiHeadAttention, FeedForward
from ztlearn.dl.layers import Dense, Embedding, PositionalEmbedding

# a character-level GPT on Shakespeare built layer by layer: the decoder column of the figure in
# Vaswani et al. (2017) without the attention over an encoder

B.seed(1)

text      = open('../../../ztlearn/datasets/text/tinyshakespeare.txt', encoding = 'utf-8').read()[:200000]
tokenizer = CharTokenizer(text) # one integer id for each distinct character
tokens    = tokenizer.encode(text)

# windows of 64 tokens; the label of a window is the same window shifted by one token. the last tenth is for validation
train_data, train_label = next_token_pairs(tokens[:180000], 64, 8)
test_data,  test_label  = next_token_pairs(tokens[180000:], 64, 64)

# optimizer definition
opt = register_opt(optimizer_name = 'adam', lr = 0.003)

# model definition
model = Sequential(init_method = 'glorot_uniform')
model.add(Embedding(tokenizer.vocab_size, 64, input_length = 64))    # embedding
model.add(PositionalEmbedding(64))                                   # learned positions
model.add(AddNorm(MultiHeadAttention(4, causal = True)))             # masked multi-head attention, add & norm
model.add(AddNorm(FeedForward(256)))                                 # feed forward, add & norm
model.add(AddNorm(MultiHeadAttention(4, causal = True)))
model.add(AddNorm(FeedForward(256)))
model.add(Dense(tokenizer.vocab_size))                               # linear (the softmax is in the loss)
# another possibility: the normalisation before the box, as in GPT-2, in place of an AddNorm line (add Residual and LayerNormalization to the imports from ztlearn.dl.layers):
#   model.add(Residual(LayerNormalization(), MultiHeadAttention(4, causal = True)))
model.compile(loss = 'sparse_categorical_crossentropy', optimizer = opt)

model.summary('shakespeare layers')

model_epochs = 5
fit_stats = model.fit(train_data,
                      train_label,
                      batch_size      = 32,
                      epochs          = model_epochs,
                      validation_data = (test_data, test_label))

# the loss is summed over the 64 tokens of a window: divide by 64 for the loss per token
for epoch in range(model_epochs):
    print('epoch {}/{}: train loss/token {:.4f} | valid loss/token {:.4f} | valid perplexity {:.2f}'.format(
          epoch + 1, model_epochs, fit_stats['train_loss'][epoch] / 64, fit_stats['valid_loss'][epoch] / 64, perplexity(fit_stats['valid_loss'][epoch], 64)))

# generate 300 characters after a prompt, sampling each one from the 20 most likely
generated = generate(model, tokenizer.encode('ROMEO:'), 300, temperature = 0.8, top_k = 20)
print('--- generated ---')
print(tokenizer.decode(generated))
print('--- end ---')

plot_metric('loss', model_epochs, fit_stats['train_loss'], fit_stats['valid_loss'], model_name = model.model_name)
