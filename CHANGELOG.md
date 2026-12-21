# Changelog

## 2.2.0 (2026-12-20)

Added since 2.1.0: padding masks and a masked loss for the encoder-decoder models, and a `log` argument on `fit` and `evaluate`. Two existing behaviours changed, as the last two items describe: `import ztlearn.__version__ as m` no longer binds the module, and the seq2seq example has new default `--lr` and `--batch-size`.

- Padding masks for the encoder-decoder models: `MultiHeadAttention.forward` and `TransformerBlock.forward` take an optional key `mask` `(N, T)`, and `CrossAttention.forward` and `DecoderBlock.forward` an optional `context_mask` `(N, S)`; masked positions get the attention weight exactly 0. `EncoderDecoder` and `Transformer` take `pad_token` (the source mask is built inside, `EncoderDecoder.decode` takes `source_mask`), `Transformer.translate` takes `end_token`, `seq2seq_pairs` takes `pad_token` (labels `-1` at padded targets), and the example takes `--min-digits` (with mixed lengths its learning rate is halved after each epoch). Without a mask or a pad token nothing changes.
- Loss: `masked_sparse_categorical_crossentropy` (also `masked_scce`, class `MaskedSparseCategoricalCrossEntropy`) is `sparse_categorical_crossentropy` that ignores the label `-1`; `Transformer.compile` defaults to it when the model has a `pad_token`.
- `Trainer.fit` and `Trainer.evaluate` take a last argument `log` (default `True`, as before). With `log = False` the call prints nothing (no START, FINISH or TIMER lines, no progress bar) and returns the same statistics; `log` must be a `bool`, and `verbose = True` with `log = False` raises `ValueError`. `LogIfBusy` honours the `log` argument of the function it wraps.
- `examples/text/seq2seq/seq2seq_transformer.py` defaults to `--lr 0.0003` and `--batch-size 32` for steadier training, and it and the Shakespeare example call `fit` with `log = False`.
- `import ztlearn; ztlearn.__version__` is now the version string. As a consequence `import ztlearn.__version__ as m` now binds the string, not the module; use `from ztlearn.__version__ import VERSION, __version__` instead.

### Unreleased

Transformer models built layer by layer with `Sequential.add`, one line for each box of figure 1 of "Attention Is All You Need". Every existing call works unchanged.

- `AddNorm(layer, dropout = 0.0, normalization = 'layer')`: the "Add & Norm" box, `Norm(x + Dropout(layer(x)))` (post-norm), with the sublayers `sublayer`, `norm` and `dropout`. Around `CrossAttention` it takes the pair `[x, context]` and its `backward` returns `[grad_x, grad_context]`.
- `takes_context`: a class attribute of `Layer` (`False`), `True` on `CrossAttention` and `DecoderBlock`, and on an `AddNorm` that of the layer it wraps. It tells `Sequential` that a layer takes the pair `[x, context]`.
- The `context` argument of `Sequential` (`Sequential(..., context = encoder)`): a model that reads the output of another `Sequential`. `add` builds the `takes_context` layers for the pair of shapes, `forward` takes the pair `[x, context]` and `backward` returns `[grad_x, grad_context]`.
- `Seq2Seq(encoder, decoder)`: joins two such models into one model with `encode`, `decode`, `fit`, `predict`, `save_weights` and one optimizer; it takes the same `(N, S + t)` input as `Transformer`.
- The four text examples (the two Shakespeare examples and the two seq2seq examples) no longer read the command line: each is a fixed, written-out model like the other examples, with the former options kept as commented alternative lines, so a different set-up is made by editing the file. The examples print the loss per token after `fit` and plot the loss.
- The functions `generate` and `translate` in `ztlearn.dl.models`: text generation for a decoder-only `Sequential` and for a `Seq2Seq` model, with the token choice of `GPT.generate` and `Transformer.translate`.
- Examples: seq2seq_layers.py builds the encoder-decoder of the figure line by line and sorts digits, and shakespeare_layers.py builds a character GPT with `Sequential.add` and writes text with `generate`.

## 2.1.0 (2026-12-19)

Added since 2.0.0: layers, a model family and examples for transformer language models and sequence-to-sequence models. No existing public name or behaviour changed.

- Composite layers: a layer can own sublayers. `Stack` and `Residual` are containers built on that. Saving, loading, freezing and the engines' release step cover nested layers.
- Activations and normalisation: the `gelu` and `silu` activations, and the last-axis layers `LayerNormalization` and `RMSNorm`. `Dense` now applies its weights to the last axis of an input of any rank from 2.
- Loss: `sparse_categorical_crossentropy` (also `scce`) takes logits and integer class ids.
- Attention: `Attention` and `MultiHeadAttention`, self-attention on `(N, T, D)` with an optional causal mask.
- Transformer blocks and positions: `FeedForward`, `TransformerBlock` (pre-norm), `PositionalEmbedding` (learned) and `PositionalEncoding` (sinusoidal).
- GPT: the `GPT` model with `generate` (greedy, temperature and top-k sampling), `CharTokenizer`, `next_token_pairs`, `perplexity`, and the example `examples/text/shakespeare/shakespeare_gpt.py`.
- Mixture of experts: `MixtureOfExperts` with top-k gating, usable as the feed-forward part of a block, and the `num_experts` and `expert_top_k` arguments of `GPT`.
- Weight tying: `TiedDense` and the `tie_weights` argument of `GPT`.
- Rotary positions: the `rotary` argument of `MultiHeadAttention` and `TransformerBlock`, and `positional = 'rotary'` on `GPT`.
- KV cache: `start_cache`, `stop_cache` and `cached_length` on the attention and positional layers, and `use_cache` on `GPT.generate`. `benchmarks/gpt_generate.py` times generation with and without it.
- Cross-attention and the decoder block: `CrossAttention` and `DecoderBlock`, layers that take a pair `[x, context]`.
- Encoder-decoder: the `EncoderDecoder` layer, the `Transformer` model with `translate`, the `seq2seq_pairs` helper, and the example `examples/text/seq2seq/seq2seq_transformer.py`.
- Backend: `sin`, `cos`, `erf`, `tril`, `cumsum`, `take_along_axis` and `argsort` on both backends, with rules for the numpy tape.

The README also states the supported Python versions (3.9 and above) correctly and has a section on the new models.
