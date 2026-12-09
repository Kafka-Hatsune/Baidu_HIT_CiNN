import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, hidden_states):
        __return_16 = False
        __return_value_10 = None
        __return_value_10 = _jst.Call(_jst.Ld(rms_layernorm))(_jst.Ld(hidden_states), _jst.Ld(_jst.Ld(self).weight), _jst.Ld(_jst.Ld(self).variance_epsilon))
        return _jst.Ld(__return_value_10)
    return forward
forward = create_forward()