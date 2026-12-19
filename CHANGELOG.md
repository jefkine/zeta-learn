# Changelog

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
