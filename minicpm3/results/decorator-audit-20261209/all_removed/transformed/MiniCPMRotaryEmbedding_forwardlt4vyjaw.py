import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, x, seq_len=None):
        __return_18 = False
        __return_value_12 = None

        def get_args_48():
            return

        def set_args_48(__args):
            pass

        def true_fn_47():
            _jst.Call(_jst.Ld(_jst.Ld(self)._set_cos_sin_cache))(seq_len=_jst.Ld(seq_len), device=_jst.Ld(_jst.Ld(x).device), dtype=_jst.Ld(_jst.Ld(x).dtype))
            return

        def false_fn_47():
            return
        _jst.IfElse(_jst.Ld(seq_len) > _jst.Ld(_jst.Ld(self).max_seq_len_cached), _jst.Ld(true_fn_47), _jst.Ld(false_fn_47), _jst.Ld(get_args_48), _jst.Ld(set_args_48), None, push_pop_names=None)
        __return_value_12 = (_jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(self).cos_cached)[:_jst.Ld(seq_len)]).to))(dtype=_jst.Ld(_jst.Ld(x).dtype)), _jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(self).sin_cached)[:_jst.Ld(seq_len)]).to))(dtype=_jst.Ld(_jst.Ld(x).dtype)))
        return _jst.Ld(__return_value_12)
    return forward
forward = create_forward()