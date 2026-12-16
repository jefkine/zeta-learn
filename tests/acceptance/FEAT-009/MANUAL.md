# FEAT-009 manual acceptance steps

Criteria that tests cannot decide. They are the two verifier-reading criteria of the spec.

## V-01 Changes are confined to the files of section 6

1. `git diff --stat 5acfb2a` lists only: `ztlearn/dl/layers/transformer/mixture.py` (new), the two `__init__.py` files (inserted lines only),
   `ztlearn/dl/layers/transformer/block.py`, `.rst` files under `docs/source/`, `CLAUDE.md`, `tests/unit/NUMPY_ONLY.md`, new unit, integration and
   regression tests, and the three locked test files of spec section 7 (exact diff checked by `test_changed_tests.py`). Any other file needs a
   reason in the implementation report.
2. `git diff 5acfb2a -- ztlearn/dl/layers/transformer/block.py`: the changes are the signature, the argument checks, the line that builds
   `feed_forward` (and the check of its output shape) and the docstring. `forward` and `backward` of `TransformerBlock` are untouched.
3. No file under `ztlearn/backend/`, `ztlearn/autodiff/`, `ztlearn/differentiation/`, no `FeedForward`, `GPT`, `Sequential` or `Layer` file changed.
4. No existing test file changed except the three of section 7.

## V-02 (optional) The class docstring teaches

Read the docstring of `MixtureOfExperts` and tick: what the gate does; what `top_k` does; that the kept set gets no gradient; the forward
and backward formulas of spec section 4; what the layer leaves out (sparse dispatch, load balancing); a reference with a URL.
`test_static_docs.py` only checks that it says every expert is computed for every position, has a reference section and a URL.
