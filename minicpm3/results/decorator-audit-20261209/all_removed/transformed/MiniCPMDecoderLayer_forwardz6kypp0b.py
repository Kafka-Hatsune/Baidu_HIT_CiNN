import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, hidden_states, attention_mask=None, attn_mask_startend_row_indices=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
        __return_14 = False
        __return_value_8 = None
        '\n    Args:\n        hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`\n        attention_mask (`torch.FloatTensor`, *optional*):\n            attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,\n            query_sequence_length, key_sequence_length)` if default attention is used.\n        output_attentions (`bool`, *optional*):\n            Whether or not to return the attentions tensors of all attention layers. See `attentions` under\n            returned tensors for more detail.\n        use_cache (`bool`, *optional*):\n            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding\n            (see `past_key_values`).\n        past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states\n    '

        def get_args_38():
            return

        def set_args_38(__args):
            pass

        def true_fn_37():
            _jst.Call(_jst.Ld(_jst.Ld(warnings).warn))('Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`')
            return

        def false_fn_37():
            return
        _jst.IfElse('padding_mask' in _jst.Ld(kwargs), _jst.Ld(true_fn_37), _jst.Ld(false_fn_37), _jst.Ld(get_args_38), _jst.Ld(set_args_38), None, push_pop_names=None)
        residual = _jst.Ld(hidden_states)
        hidden_states = _jst.Call(_jst.Ld(_jst.Ld(self).input_layernorm))(_jst.Ld(hidden_states))
        attention_kwargs = _jst.Ld(dict)(hidden_states=_jst.Ld(hidden_states), attention_mask=_jst.Ld(attention_mask), position_ids=_jst.Ld(position_ids), past_key_value=_jst.Ld(past_key_value), output_attentions=_jst.Ld(output_attentions), use_cache=_jst.Ld(use_cache), **_jst.Ld(kwargs))

        def get_args_39():
            nonlocal attention_kwargs
            return (_jst.Ld(attention_kwargs),)

        def set_args_39(__args):
            nonlocal attention_kwargs
            attention_kwargs, = _jst.Ld(__args)

        def true_fn_38():
            nonlocal attention_kwargs
            _jst.Ld(attention_kwargs)['attn_mask_startend_row_indices'] = _jst.Ld(attn_mask_startend_row_indices)
            return

        def false_fn_38():
            nonlocal attention_kwargs
            return
        _jst.IfElse(_jst.Not(_jst.Ld(isinstance)(_jst.Ld(_jst.Ld(self).self_attn), _jst.Ld(MiniCPMSdpaAttention))), _jst.Ld(true_fn_38), _jst.Ld(false_fn_38), _jst.Ld(get_args_39), _jst.Ld(set_args_39), ('attention_kwargs',), push_pop_names=None)
        hidden_states, self_attn_weights, present_key_value = _jst.Call(_jst.Ld(_jst.Ld(self).self_attn))(**_jst.Ld(attention_kwargs))
        hidden_states = _jst.Ld(residual) + _jst.Ld(hidden_states) * (_jst.Ld(_jst.Ld(self).scale_depth) / _jst.Call(_jst.Ld(_jst.Ld(math).sqrt))(_jst.Ld(_jst.Ld(self).num_hidden_layers)))
        residual = _jst.Ld(hidden_states)
        hidden_states = _jst.Call(_jst.Ld(_jst.Ld(self).post_attention_layernorm))(_jst.Ld(hidden_states))
        hidden_states = _jst.Call(_jst.Ld(_jst.Ld(self).mlp))(_jst.Ld(hidden_states))
        hidden_states = _jst.Ld(residual) + _jst.Ld(hidden_states) * (_jst.Ld(_jst.Ld(self).scale_depth) / _jst.Call(_jst.Ld(_jst.Ld(math).sqrt))(_jst.Ld(_jst.Ld(self).num_hidden_layers)))
        outputs = (_jst.Ld(hidden_states),)

        def get_args_40():
            nonlocal outputs
            return (_jst.Ld(outputs),)

        def set_args_40(__args):
            nonlocal outputs
            outputs, = _jst.Ld(__args)

        def true_fn_39():
            nonlocal outputs
            outputs += (_jst.Ld(self_attn_weights),)
            return

        def false_fn_39():
            nonlocal outputs
            return
        _jst.IfElse(_jst.Ld(output_attentions), _jst.Ld(true_fn_39), _jst.Ld(false_fn_39), _jst.Ld(get_args_40), _jst.Ld(set_args_40), ('outputs',), push_pop_names=None)

        def get_args_41():
            nonlocal outputs
            return (_jst.Ld(outputs),)

        def set_args_41(__args):
            nonlocal outputs
            outputs, = _jst.Ld(__args)

        def true_fn_40():
            nonlocal outputs
            outputs += (_jst.Ld(present_key_value),)
            return

        def false_fn_40():
            nonlocal outputs
            return
        _jst.IfElse(_jst.Ld(use_cache), _jst.Ld(true_fn_40), _jst.Ld(false_fn_40), _jst.Ld(get_args_41), _jst.Ld(set_args_41), ('outputs',), push_pop_names=None)
        __return_value_8 = _jst.Ld(outputs)
        return _jst.Ld(__return_value_8)
    return forward
forward = create_forward()