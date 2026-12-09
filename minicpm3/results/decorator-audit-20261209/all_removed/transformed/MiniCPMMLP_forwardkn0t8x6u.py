import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, x):
        up_proj_slices = _jst.UndefinedVar('up_proj_slices')
        up_proj = _jst.UndefinedVar('up_proj')
        intermediate_states = _jst.UndefinedVar('intermediate_states')
        gate_proj_slices = _jst.UndefinedVar('gate_proj_slices')
        gate_proj = _jst.UndefinedVar('gate_proj')
        down_proj_slices = _jst.UndefinedVar('down_proj_slices')
        down_proj = _jst.UndefinedVar('down_proj')
        __return_21 = False
        __return_value_15 = None

        def get_args_49():
            nonlocal down_proj, down_proj_slices, gate_proj, gate_proj_slices, intermediate_states, up_proj, up_proj_slices
            return (_jst.Ld(down_proj), _jst.Ld(down_proj_slices), _jst.Ld(gate_proj), _jst.Ld(gate_proj_slices), _jst.Ld(intermediate_states), _jst.Ld(up_proj), _jst.Ld(up_proj_slices))

        def set_args_49(__args):
            nonlocal down_proj, down_proj_slices, gate_proj, gate_proj_slices, intermediate_states, up_proj, up_proj_slices
            down_proj, down_proj_slices, gate_proj, gate_proj_slices, intermediate_states, up_proj, up_proj_slices = _jst.Ld(__args)

        def true_fn_48():
            nonlocal down_proj, down_proj_slices, gate_proj, gate_proj_slices, intermediate_states, up_proj, up_proj_slices
            gate_proj_slices = _jst.Ld(_jst.Ld(paddle).split)(_jst.Ld(_jst.Ld(_jst.Ld(self).gate_proj).weight), _jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp), axis=1)
            up_proj_slices = _jst.Ld(_jst.Ld(paddle).split)(_jst.Ld(_jst.Ld(_jst.Ld(self).up_proj).weight), _jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp), axis=1)
            down_proj_slices = _jst.Ld(_jst.Ld(paddle).split)(_jst.Ld(_jst.Ld(_jst.Ld(self).down_proj).weight), _jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp), axis=0)
            gate_proj = _jst.Ld(_jst.Ld(paddle).cat)([_jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(nn).functional).linear))(_jst.Ld(x), _jst.Ld(_jst.Ld(gate_proj_slices)[_jst.Ld(i)])) for i in _jst.Call(_jst.Ld(range))(_jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp))], dim=-1)
            up_proj = _jst.Ld(_jst.Ld(paddle).cat)([_jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(nn).functional).linear))(_jst.Ld(x), _jst.Ld(_jst.Ld(up_proj_slices)[_jst.Ld(i)])) for i in _jst.Call(_jst.Ld(range))(_jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp))], dim=-1)
            intermediate_states = _jst.Ld(_jst.Ld(paddle).split)(_jst.Call(_jst.Ld(_jst.Ld(self).act_fn))(_jst.Ld(gate_proj)) * _jst.Ld(up_proj), _jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp), axis=2)
            down_proj = [_jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(nn).functional).linear))(_jst.Ld(_jst.Ld(intermediate_states)[_jst.Ld(i)]), _jst.Ld(_jst.Ld(down_proj_slices)[_jst.Ld(i)])) for i in _jst.Call(_jst.Ld(range))(_jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp))]
            down_proj = _jst.Ld(sum)(_jst.Ld(down_proj))
            return

        def false_fn_48():
            nonlocal down_proj, down_proj_slices, gate_proj, gate_proj_slices, intermediate_states, up_proj, up_proj_slices
            down_proj = _jst.Call(_jst.Ld(_jst.Ld(self).down_proj))(_jst.Call(_jst.Ld(_jst.Ld(self).act_fn))(_jst.Call(_jst.Ld(_jst.Ld(self).gate_proj))(_jst.Ld(x))) * _jst.Call(_jst.Ld(_jst.Ld(self).up_proj))(_jst.Ld(x)))
            return
        _jst.IfElse(_jst.Ld(_jst.Ld(_jst.Ld(self).config).pretraining_tp) > 1, _jst.Ld(true_fn_48), _jst.Ld(false_fn_48), _jst.Ld(get_args_49), _jst.Ld(set_args_49), ('down_proj', 'down_proj_slices', 'gate_proj', 'gate_proj_slices', 'intermediate_states', 'up_proj', 'up_proj_slices'), push_pop_names=None)
        __return_value_15 = _jst.Ld(down_proj)
        return _jst.Ld(__return_value_15)
    return forward
forward = create_forward()