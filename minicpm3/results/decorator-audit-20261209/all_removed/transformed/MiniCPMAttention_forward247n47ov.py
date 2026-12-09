import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, attn_mask_startend_row_indices=None, position_embeddings=None, use_cache=False, **kwargs):
        cache_kwargs = _jst.UndefinedVar('cache_kwargs')
        __return_15 = False
        __return_value_9 = None

        def get_args_42():
            return

        def set_args_42(__args):
            pass

        def true_fn_41():
            _jst.Call(_jst.Ld(_jst.Ld(warnings).warn))('Passing `padding_mask` is deprecated, use `attention_mask` instead.')
            return

        def false_fn_41():
            return
        _jst.IfElse('padding_mask' in _jst.Ld(kwargs), _jst.Ld(true_fn_41), _jst.Ld(false_fn_41), _jst.Ld(get_args_42), _jst.Ld(set_args_42), None, push_pop_names=None)
        bsz, q_len, _ = _jst.Shape(_jst.Ld(hidden_states))
        q = _jst.Call(_jst.Ld(_jst.Ld(self).q_b_proj))(_jst.Call(_jst.Ld(_jst.Ld(self).q_a_layernorm))(_jst.Call(_jst.Ld(_jst.Ld(self).q_a_proj))(_jst.Ld(hidden_states))))
        q = _jst.Call(_jst.Ld(_jst.Call(_jst.Ld(_jst.Ld(q).reshape))([_jst.Ld(bsz), _jst.Ld(q_len), _jst.Ld(_jst.Ld(self).num_heads), _jst.Ld(_jst.Ld(self).q_head_dim)]).transpose))([0, 2, 1, 3])
        q_nope, q_pe = _jst.Ld(_jst.Ld(paddle).split)(_jst.Ld(q), [_jst.Ld(_jst.Ld(self).qk_nope_head_dim), _jst.Ld(_jst.Ld(self).qk_rope_head_dim)], axis=-1)
        compressed_kv = _jst.Call(_jst.Ld(_jst.Ld(self).kv_a_proj_with_mqa))(_jst.Ld(hidden_states))
        compressed_kv, k_pe = _jst.Ld(_jst.Ld(paddle).split)(_jst.Ld(compressed_kv), [_jst.Ld(_jst.Ld(self).kv_lora_rank), _jst.Ld(_jst.Ld(self).qk_rope_head_dim)], axis=-1)
        k_pe = _jst.Call(_jst.Ld(_jst.Call(_jst.Ld(_jst.Ld(k_pe).reshape))([_jst.Ld(bsz), _jst.Ld(q_len), 1, _jst.Ld(_jst.Ld(self).qk_rope_head_dim)]).transpose))([0, 2, 1, 3])
        kv = _jst.Call(_jst.Ld(_jst.Ld(self).kv_b_proj))(_jst.Call(_jst.Ld(_jst.Ld(self).kv_a_layernorm))(_jst.Ld(compressed_kv)))
        kv = _jst.Call(_jst.Ld(_jst.Call(_jst.Ld(_jst.Ld(kv).reshape))([_jst.Ld(bsz), _jst.Ld(q_len), _jst.Ld(_jst.Ld(self).num_heads), _jst.Ld(_jst.Ld(self).qk_nope_head_dim) + _jst.Ld(_jst.Ld(self).v_head_dim)]).transpose))([0, 2, 1, 3])
        k_nope, value_states = _jst.Ld(_jst.Ld(paddle).split)(_jst.Ld(kv), [_jst.Ld(_jst.Ld(self).qk_nope_head_dim), _jst.Ld(_jst.Ld(self).v_head_dim)], axis=-1)
        kv_seq_len = _jst.Ld(_jst.Shape(_jst.Ld(value_states))[-2])

        def get_args_44():
            nonlocal kv_seq_len
            return (_jst.Ld(kv_seq_len),)

        def set_args_44(__args):
            nonlocal kv_seq_len
            kv_seq_len, = _jst.Ld(__args)

        def true_fn_43():
            nonlocal kv_seq_len

            def get_args_43():
                return

            def set_args_43(__args):
                pass

            def true_fn_42():
                raise _jst.Ld(ValueError)(f'The cache structure has changed. If you are using {_jst.Ld(_jst.Ld(_jst.Ld(self).__class__).__name__)} for auto-regressive decoding with k/v caching, please initialize it with a layer index.')
                return

            def false_fn_42():
                return
            _jst.IfElse(_jst.Ld(_jst.Ld(self).layer_idx) is None, _jst.Ld(true_fn_42), _jst.Ld(false_fn_42), _jst.Ld(get_args_43), _jst.Ld(set_args_43), None, push_pop_names=None)
            kv_seq_len += _jst.Call(_jst.Ld(_jst.Ld(past_key_value).get_seq_length))(_jst.Ld(_jst.Ld(self).layer_idx))
            return

        def false_fn_43():
            nonlocal kv_seq_len
            return
        _jst.IfElse(_jst.Ld(past_key_value) is not None, _jst.Ld(true_fn_43), _jst.Ld(false_fn_43), _jst.Ld(get_args_44), _jst.Ld(set_args_44), ('kv_seq_len',), push_pop_names=None)
        cos, sin = _jst.Call(_jst.Ld(_jst.Ld(self).rotary_emb))(_jst.Ld(value_states), seq_len=_jst.Ld(kv_seq_len))
        q_pe, k_pe = _jst.Call(_jst.Ld(apply_rotary_pos_emb))(_jst.Ld(q_pe), _jst.Ld(k_pe), _jst.Ld(cos), _jst.Ld(sin), _jst.Ld(position_ids))
        k_pe = _jst.Call(_jst.Ld(_jst.Ld(k_pe).expand))([_jst.Ld(bsz), _jst.Ld(_jst.Ld(self).num_heads), _jst.Ld(q_len), _jst.Ld(_jst.Ld(self).qk_rope_head_dim)])
        query_states = _jst.Ld(_jst.Ld(paddle).cat)([_jst.Ld(q_nope), _jst.Ld(q_pe)], axis=-1)
        key_states = _jst.Ld(_jst.Ld(paddle).cat)([_jst.Ld(k_nope), _jst.Ld(k_pe)], axis=-1)

        def get_args_45():
            nonlocal cache_kwargs, key_states, value_states
            return (_jst.Ld(cache_kwargs), _jst.Ld(key_states), _jst.Ld(value_states))

        def set_args_45(__args):
            nonlocal cache_kwargs, key_states, value_states
            cache_kwargs, key_states, value_states = _jst.Ld(__args)

        def true_fn_44():
            nonlocal cache_kwargs, key_states, value_states
            cache_kwargs = {'sin': _jst.Ld(sin), 'cos': _jst.Ld(cos)}
            key_states, value_states = _jst.Call(_jst.Ld(_jst.Ld(past_key_value).update))(_jst.Ld(key_states), _jst.Ld(value_states), _jst.Ld(_jst.Ld(self).layer_idx), _jst.Ld(cache_kwargs))
            return

        def false_fn_44():
            nonlocal cache_kwargs, key_states, value_states
            return
        _jst.IfElse(_jst.Ld(past_key_value) is not None, _jst.Ld(true_fn_44), _jst.Ld(false_fn_44), _jst.Ld(get_args_45), _jst.Ld(set_args_45), ('cache_kwargs', 'key_states', 'value_states'), push_pop_names=None)
        kv_seq_len = _jst.Ld(_jst.Shape(_jst.Ld(key_states))[-2])
        attn_weights = _jst.Ld(_jst.Ld(paddle).matmul)(_jst.Ld(query_states), _jst.Call(_jst.Ld(_jst.Ld(key_states).transpose))([0, 1, 3, 2])) * _jst.Ld(_jst.Ld(self).softmax_scale)

        def get_args_46():
            nonlocal attn_weights
            return (_jst.Ld(attn_weights),)

        def set_args_46(__args):
            nonlocal attn_weights
            attn_weights, = _jst.Ld(__args)

        def true_fn_45():
            nonlocal attn_weights
            attn_weights = _jst.Ld(attn_weights) + _jst.Ld(attention_mask)
            return

        def false_fn_45():
            nonlocal attn_weights
            return
        _jst.IfElse(_jst.Ld(attention_mask) is not None, _jst.Ld(true_fn_45), _jst.Ld(false_fn_45), _jst.Ld(get_args_46), _jst.Ld(set_args_46), ('attn_weights',), push_pop_names=None)
        attn_weights = _jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(paddle).nn).functional).softmax)(_jst.Call(_jst.Ld(_jst.Ld(attn_weights).astype))(_jst.Ld(_jst.Ld(paddle).float32)), axis=-1).astype))(_jst.Ld(_jst.Ld(query_states).dtype))
        attn_weights = _jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(paddle).nn).functional).dropout)(_jst.Ld(attn_weights), p=_jst.Ld(_jst.Ld(self).attention_dropout), training=_jst.Ld(_jst.Ld(self).training))
        attn_output = _jst.Ld(_jst.Ld(paddle).matmul)(_jst.Ld(attn_weights), _jst.Ld(value_states))
        attn_output = _jst.Call(_jst.Ld(_jst.Ld(attn_output).transpose))([0, 2, 1, 3])
        attn_output = _jst.Call(_jst.Ld(_jst.Ld(attn_output).reshape))([_jst.Ld(bsz), _jst.Ld(q_len), _jst.Ld(_jst.Ld(self).num_heads) * _jst.Ld(_jst.Ld(self).v_head_dim)])
        attn_output = _jst.Call(_jst.Ld(_jst.Ld(self).o_proj))(_jst.Ld(attn_output))

        def get_args_47():
            nonlocal attn_weights
            return (_jst.Ld(attn_weights),)

        def set_args_47(__args):
            nonlocal attn_weights
            attn_weights, = _jst.Ld(__args)

        def true_fn_46():
            nonlocal attn_weights
            attn_weights = None
            return

        def false_fn_46():
            nonlocal attn_weights
            return
        _jst.IfElse(_jst.Not(_jst.Ld(output_attentions)), _jst.Ld(true_fn_46), _jst.Ld(false_fn_46), _jst.Ld(get_args_47), _jst.Ld(set_args_47), ('attn_weights',), push_pop_names=None)
        __return_value_9 = (_jst.Ld(attn_output), _jst.Ld(attn_weights), _jst.Ld(past_key_value))
        return _jst.Ld(__return_value_9)
    return forward
forward = create_forward()