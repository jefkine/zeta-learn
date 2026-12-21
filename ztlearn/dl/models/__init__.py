# -*- coding: utf-8 -*-

# import file
from . import sequential
from . import decisions
from . import gpt

# sequential
from .sequential import Sequential

# gpt
from .gpt import GPT

# transformer (encoder-decoder)
from . import choice
from . import transformer
from .transformer import Transformer

# seq2seq (two sequential models joined)
from . import seq2seq
from .seq2seq import Seq2Seq

# generation functions
from . import generation
from .generation import generate
from .generation import translate
