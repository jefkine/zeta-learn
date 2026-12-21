# -*- coding: utf-8 -*-

from ztlearn.utils import *
from ztlearn import backend as B
from ztlearn.dl.models import GPT
from ztlearn.optimizers import register_opt

# a character-level GPT (Radford et al., 2018) on Shakespeare: it learns to predict the next character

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
# arguments: vocab_size, max_length, embedding_dim, num_layers, num_heads
model = GPT(tokenizer.vocab_size, 64, 64, 2, 4)
# other possibilities, in place of the line above:
#   a mixture of four experts in each block, two kept per position:    GPT(tokenizer.vocab_size, 64, 64, 2, 4, num_experts = 4, expert_top_k = 2)
#   the embedding matrix reused as the output matrix (weight tying):   GPT(tokenizer.vocab_size, 64, 64, 2, 4, tie_weights = True)
#   rotary positions inside the attention layers:                      GPT(tokenizer.vocab_size, 64, 64, 2, 4, positional = 'rotary')
model.compile(optimizer = opt)

model.summary('shakespeare gpt')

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
generated = model.generate(tokenizer.encode('ROMEO:'), 300, temperature = 0.8, top_k = 20)
print('--- generated ---')
print(tokenizer.decode(generated))
print('--- end ---')

plot_metric('loss', model_epochs, fit_stats['train_loss'], fit_stats['valid_loss'], model_name = model.model_name)
