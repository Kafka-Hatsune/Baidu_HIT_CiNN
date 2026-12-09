import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None):

        def _orig_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None):
            v = _jst.UndefinedVar('v')
            seq_length = _jst.UndefinedVar('seq_length')
            layer_outputs = _jst.UndefinedVar('layer_outputs')
            device = _jst.UndefinedVar('device')
            decoder_layer = _jst.UndefinedVar('decoder_layer')
            batch_size = _jst.UndefinedVar('batch_size')
            __return_4 = False
            __return_3 = False
            __return_value_2 = None
            output_attentions = _jst.IfElse(_jst.Ld(output_attentions) is not None, lambda: _jst.Ld(output_attentions), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).output_attentions), lambda: None, lambda args: None, None, push_pop_names=None)
            output_hidden_states = _jst.IfElse(_jst.Ld(output_hidden_states) is not None, lambda: _jst.Ld(output_hidden_states), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).output_hidden_states), lambda: None, lambda args: None, None, push_pop_names=None)
            use_cache = _jst.IfElse(_jst.Ld(use_cache) is not None, lambda: _jst.Ld(use_cache), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).use_cache), lambda: None, lambda args: None, None, push_pop_names=None)
            return_dict = _jst.IfElse(_jst.Ld(return_dict) is not None, lambda: _jst.Ld(return_dict), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).use_return_dict), lambda: None, lambda args: None, None, push_pop_names=None)

            def get_args_5():
                nonlocal batch_size, seq_length
                return (_jst.Ld(batch_size), _jst.Ld(seq_length))

            def set_args_5(__args):
                nonlocal batch_size, seq_length
                batch_size, seq_length = _jst.Ld(__args)

            def true_fn_4():
                nonlocal batch_size, seq_length
                raise _jst.Ld(ValueError)('You cannot specify both input_ids and inputs_embeds at the same time')
                return

            def false_fn_4():
                nonlocal batch_size, seq_length

                def get_args_4():
                    nonlocal batch_size, seq_length
                    return (_jst.Ld(batch_size), _jst.Ld(seq_length))

                def set_args_4(__args):
                    nonlocal batch_size, seq_length
                    batch_size, seq_length = _jst.Ld(__args)

                def true_fn_3():
                    nonlocal batch_size, seq_length
                    batch_size, seq_length = _jst.Ld(_jst.Shape(_jst.Ld(input_ids))[:2])
                    return

                def false_fn_3():
                    nonlocal batch_size, seq_length

                    def get_args_3():
                        nonlocal batch_size, seq_length
                        return (_jst.Ld(batch_size), _jst.Ld(seq_length))

                    def set_args_3(__args):
                        nonlocal batch_size, seq_length
                        batch_size, seq_length = _jst.Ld(__args)

                    def true_fn_2():
                        nonlocal batch_size, seq_length
                        batch_size, seq_length = _jst.Ld(_jst.Shape(_jst.Ld(inputs_embeds))[:2])
                        return

                    def false_fn_2():
                        nonlocal batch_size, seq_length
                        raise _jst.Ld(ValueError)('You have to specify either input_ids or inputs_embeds')
                        return
                    _jst.IfElse(_jst.Ld(inputs_embeds) is not None, _jst.Ld(true_fn_2), _jst.Ld(false_fn_2), _jst.Ld(get_args_3), _jst.Ld(set_args_3), ('batch_size', 'seq_length'), push_pop_names=None)
                    return
                _jst.IfElse(_jst.Ld(input_ids) is not None, _jst.Ld(true_fn_3), _jst.Ld(false_fn_3), _jst.Ld(get_args_4), _jst.Ld(set_args_4), ('batch_size', 'seq_length'), push_pop_names=None)
                return
            _jst.IfElse(_jst.And(lambda: _jst.Ld(input_ids) is not None, lambda: _jst.Ld(inputs_embeds) is not None), _jst.Ld(true_fn_4), _jst.Ld(false_fn_4), _jst.Ld(get_args_5), _jst.Ld(set_args_5), ('batch_size', 'seq_length'), push_pop_names=None)

            def get_args_7():
                nonlocal use_cache
                return (_jst.Ld(use_cache),)

            def set_args_7(__args):
                nonlocal use_cache
                use_cache, = _jst.Ld(__args)

            def true_fn_6():
                nonlocal use_cache

                def get_args_6():
                    nonlocal use_cache
                    return (_jst.Ld(use_cache),)

                def set_args_6(__args):
                    nonlocal use_cache
                    use_cache, = _jst.Ld(__args)

                def true_fn_5():
                    nonlocal use_cache
                    _jst.Call(_jst.Ld(_jst.Ld(logger).warning_once))('`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...')
                    use_cache = False
                    return

                def false_fn_5():
                    nonlocal use_cache
                    return
                _jst.IfElse(_jst.Ld(use_cache), _jst.Ld(true_fn_5), _jst.Ld(false_fn_5), _jst.Ld(get_args_6), _jst.Ld(set_args_6), ('use_cache',), push_pop_names=None)
                return

            def false_fn_6():
                nonlocal use_cache
                return
            _jst.IfElse(_jst.And(lambda: _jst.Ld(_jst.Ld(self).gradient_checkpointing), lambda: _jst.Ld(_jst.Ld(self).training)), _jst.Ld(true_fn_6), _jst.Ld(false_fn_6), _jst.Ld(get_args_7), _jst.Ld(set_args_7), ('use_cache',), push_pop_names=None)
            past_key_values_length = 0

            def get_args_9():
                nonlocal past_key_values, past_key_values_length
                return (_jst.Ld(past_key_values), _jst.Ld(past_key_values_length))

            def set_args_9(__args):
                nonlocal past_key_values, past_key_values_length
                past_key_values, past_key_values_length = _jst.Ld(__args)

            def true_fn_8():
                nonlocal past_key_values, past_key_values_length

                def get_args_8():
                    nonlocal past_key_values
                    return (_jst.Ld(past_key_values),)

                def set_args_8(__args):
                    nonlocal past_key_values
                    past_key_values, = _jst.Ld(__args)

                def true_fn_7():
                    nonlocal past_key_values
                    past_key_values = _jst.Call(_jst.Ld(DynamicCache))()
                    return

                def false_fn_7():
                    nonlocal past_key_values
                    return
                _jst.IfElse(_jst.Ld(past_key_values) is None, _jst.Ld(true_fn_7), _jst.Ld(false_fn_7), _jst.Ld(get_args_8), _jst.Ld(set_args_8), ('past_key_values',), push_pop_names=None)
                past_key_values_length = _jst.Call(_jst.Ld(_jst.Ld(past_key_values).get_seq_length))(_jst.Ld(seq_length))
                return

            def false_fn_8():
                nonlocal past_key_values, past_key_values_length
                return
            _jst.IfElse(_jst.Ld(use_cache), _jst.Ld(true_fn_8), _jst.Ld(false_fn_8), _jst.Ld(get_args_9), _jst.Ld(set_args_9), ('past_key_values', 'past_key_values_length'), push_pop_names=None)

            def get_args_10():
                nonlocal device, position_ids
                return (_jst.Ld(device), _jst.Ld(position_ids))

            def set_args_10(__args):
                nonlocal device, position_ids
                device, position_ids = _jst.Ld(__args)

            def true_fn_9():
                nonlocal device, position_ids
                device = _jst.IfElse(_jst.Ld(input_ids) is not None, lambda: _jst.Ld(_jst.Ld(input_ids).device), lambda: _jst.Ld(_jst.Ld(inputs_embeds).device), lambda: None, lambda args: None, None, push_pop_names=None)
                position_ids = _jst.Ld(_jst.Ld(paddle).arange)(_jst.Ld(past_key_values_length), _jst.Ld(seq_length) + _jst.Ld(past_key_values_length), dtype=_jst.Ld(_jst.Ld(paddle).long), device=_jst.Ld(device))
                position_ids = _jst.Call(_jst.Ld(_jst.Ld(position_ids).unsqueeze))(0)
                return

            def false_fn_9():
                nonlocal device, position_ids
                return
            _jst.IfElse(_jst.Ld(position_ids) is None, _jst.Ld(true_fn_9), _jst.Ld(false_fn_9), _jst.Ld(get_args_10), _jst.Ld(set_args_10), ('device', 'position_ids'), push_pop_names=None)

            def get_args_11():
                nonlocal inputs_embeds
                return (_jst.Ld(inputs_embeds),)

            def set_args_11(__args):
                nonlocal inputs_embeds
                inputs_embeds, = _jst.Ld(__args)

            def true_fn_10():
                nonlocal inputs_embeds
                inputs_embeds = _jst.Call(_jst.Ld(_jst.Ld(self).embed_tokens))(_jst.Ld(input_ids)) * _jst.Ld(_jst.Ld(_jst.Ld(self).config).scale_emb)
                return

            def false_fn_10():
                nonlocal inputs_embeds
                return
            _jst.IfElse(_jst.Ld(inputs_embeds) is None, _jst.Ld(true_fn_10), _jst.Ld(false_fn_10), _jst.Ld(get_args_11), _jst.Ld(set_args_11), ('inputs_embeds',), push_pop_names=None)
            attn_mask_startend_row_indices = None
            mask_kwargs = {'config': _jst.Ld(_jst.Ld(self).config), 'inputs_embeds': _jst.Ld(inputs_embeds), 'batch_size': _jst.Ld(batch_size), 'seq_length': _jst.Ld(seq_length), 'cache_length': _jst.Ld(past_key_values_length), 'attention_mask': _jst.Ld(attention_mask), 'attn_mask_startend_row_indices': _jst.Ld(attn_mask_startend_row_indices), 'prepare_decoder_attention_mask': _jst.Ld(_jst.Ld(self)._prepare_decoder_attention_mask)}
            causal_attention_mask, attn_mask_startend_row_indices = _jst.Call(_jst.Ld(create_causal_mask_and_row_indices))(**_jst.Ld(mask_kwargs))
            hidden_states = _jst.Ld(inputs_embeds)
            all_hidden_states = _jst.IfElse(_jst.Ld(output_hidden_states), lambda: (), lambda: None, lambda: None, lambda args: None, None, push_pop_names=None)
            all_self_attns = _jst.IfElse(_jst.Ld(output_attentions), lambda: (), lambda: None, lambda: None, lambda args: None, None, push_pop_names=None)
            next_decoder_cache = None
            __for_loop_iter_iterator_0 = _jst.Indexable(_jst.Ld(_jst.Ld(self).layers))
            __for_loop_var_index_0 = 0
            __for_loop_var_len_0 = _jst.Len(_jst.Ld(__for_loop_iter_iterator_0))

            def for_loop_condition_0():
                nonlocal __for_loop_var_index_0, all_hidden_states, all_self_attns, decoder_layer, hidden_states, layer_outputs, next_decoder_cache
                return _jst.Ld(__for_loop_var_index_0) < _jst.Ld(__for_loop_var_len_0)

            def for_loop_body_0():
                nonlocal __for_loop_var_index_0, all_hidden_states, all_self_attns, decoder_layer, hidden_states, layer_outputs, next_decoder_cache
                __for_loop_iter_var_0 = _jst.Ld(_jst.Ld(__for_loop_iter_iterator_0)[_jst.Ld(__for_loop_var_index_0)])
                decoder_layer = _jst.Unpack(__for_loop_iter_var_0, 1)

                def get_args_12():
                    nonlocal all_hidden_states
                    return (_jst.Ld(all_hidden_states),)

                def set_args_12(__args):
                    nonlocal all_hidden_states
                    all_hidden_states, = _jst.Ld(__args)

                def true_fn_11():
                    nonlocal all_hidden_states
                    all_hidden_states += (_jst.Ld(hidden_states),)
                    return

                def false_fn_11():
                    nonlocal all_hidden_states
                    return
                _jst.IfElse(_jst.Ld(output_hidden_states), _jst.Ld(true_fn_11), _jst.Ld(false_fn_11), _jst.Ld(get_args_12), _jst.Ld(set_args_12), ('all_hidden_states',), push_pop_names=None)

                def get_args_13():
                    nonlocal layer_outputs
                    return (_jst.Ld(layer_outputs),)

                def set_args_13(__args):
                    nonlocal layer_outputs
                    layer_outputs, = _jst.Ld(__args)

                def true_fn_12():
                    nonlocal layer_outputs
                    layer_outputs = _jst.Call(_jst.Ld(_jst.Ld(self)._gradient_checkpointing_func))(_jst.Ld(_jst.Ld(decoder_layer).__call__), _jst.Ld(hidden_states), _jst.Ld(attention_mask), _jst.Ld(position_ids), _jst.Ld(past_key_values), _jst.Ld(output_attentions), _jst.Ld(use_cache))
                    return

                def false_fn_12():
                    nonlocal layer_outputs
                    layer_outputs = _jst.Call(_jst.Ld(decoder_layer))(_jst.Ld(hidden_states), _jst.Ld(causal_attention_mask), _jst.Ld(attn_mask_startend_row_indices), position_ids=_jst.Ld(position_ids), past_key_value=_jst.Ld(past_key_values), output_attentions=_jst.Ld(output_attentions), use_cache=_jst.Ld(use_cache))
                    return
                _jst.IfElse(_jst.And(lambda: _jst.Ld(_jst.Ld(self).gradient_checkpointing), lambda: _jst.Ld(_jst.Ld(self).training)), _jst.Ld(true_fn_12), _jst.Ld(false_fn_12), _jst.Ld(get_args_13), _jst.Ld(set_args_13), ('layer_outputs',), push_pop_names=None)
                hidden_states = _jst.Ld(_jst.Ld(layer_outputs)[0])

                def get_args_14():
                    nonlocal next_decoder_cache
                    return (_jst.Ld(next_decoder_cache),)

                def set_args_14(__args):
                    nonlocal next_decoder_cache
                    next_decoder_cache, = _jst.Ld(__args)

                def true_fn_13():
                    nonlocal next_decoder_cache
                    next_decoder_cache = _jst.Ld(_jst.Ld(layer_outputs)[_jst.IfElse(_jst.Ld(output_attentions), lambda: 2, lambda: 1, lambda: None, lambda args: None, None, push_pop_names=None)])
                    return

                def false_fn_13():
                    nonlocal next_decoder_cache
                    return
                _jst.IfElse(_jst.Ld(use_cache), _jst.Ld(true_fn_13), _jst.Ld(false_fn_13), _jst.Ld(get_args_14), _jst.Ld(set_args_14), ('next_decoder_cache',), push_pop_names=None)

                def get_args_15():
                    nonlocal all_self_attns
                    return (_jst.Ld(all_self_attns),)

                def set_args_15(__args):
                    nonlocal all_self_attns
                    all_self_attns, = _jst.Ld(__args)

                def true_fn_14():
                    nonlocal all_self_attns
                    all_self_attns += (_jst.Ld(_jst.Ld(layer_outputs)[1]),)
                    return

                def false_fn_14():
                    nonlocal all_self_attns
                    return
                _jst.IfElse(_jst.Ld(output_attentions), _jst.Ld(true_fn_14), _jst.Ld(false_fn_14), _jst.Ld(get_args_15), _jst.Ld(set_args_15), ('all_self_attns',), push_pop_names=None)
                __for_loop_var_index_0 += 1

            def get_args_2():
                nonlocal __for_loop_var_index_0, all_hidden_states, all_self_attns, decoder_layer, hidden_states, layer_outputs, next_decoder_cache
                return (_jst.Ld(__for_loop_var_index_0), _jst.Ld(all_hidden_states), _jst.Ld(all_self_attns), _jst.Ld(decoder_layer), _jst.Ld(hidden_states), _jst.Ld(layer_outputs), _jst.Ld(next_decoder_cache))

            def set_args_2(__args):
                nonlocal __for_loop_var_index_0, all_hidden_states, all_self_attns, decoder_layer, hidden_states, layer_outputs, next_decoder_cache
                __for_loop_var_index_0, all_hidden_states, all_self_attns, decoder_layer, hidden_states, layer_outputs, next_decoder_cache = _jst.Ld(__args)
            _jst.While(_jst.Ld(for_loop_condition_0), _jst.Ld(for_loop_body_0), _jst.Ld(get_args_2), _jst.Ld(set_args_2), return_name_ids=('__for_loop_var_index_0', 'all_hidden_states', 'all_self_attns', 'decoder_layer', 'hidden_states', 'layer_outputs', 'next_decoder_cache'), push_pop_names=None)
            hidden_states = _jst.Call(_jst.Ld(_jst.Ld(self).norm))(_jst.Ld(hidden_states))

            def get_args_16():
                nonlocal all_hidden_states
                return (_jst.Ld(all_hidden_states),)

            def set_args_16(__args):
                nonlocal all_hidden_states
                all_hidden_states, = _jst.Ld(__args)

            def true_fn_15():
                nonlocal all_hidden_states
                all_hidden_states += (_jst.Ld(hidden_states),)
                return

            def false_fn_15():
                nonlocal all_hidden_states
                return
            _jst.IfElse(_jst.Ld(output_hidden_states), _jst.Ld(true_fn_15), _jst.Ld(false_fn_15), _jst.Ld(get_args_16), _jst.Ld(set_args_16), ('all_hidden_states',), push_pop_names=None)
            next_cache = None

            def get_args_17():
                nonlocal next_cache
                return (_jst.Ld(next_cache),)

            def set_args_17(__args):
                nonlocal next_cache
                next_cache, = _jst.Ld(__args)

            def true_fn_16():
                nonlocal next_cache
                next_cache = _jst.Ld(next_decoder_cache)
                return

            def false_fn_16():
                nonlocal next_cache
                return
            _jst.IfElse(_jst.Ld(use_cache), _jst.Ld(true_fn_16), _jst.Ld(false_fn_16), _jst.Ld(get_args_17), _jst.Ld(set_args_17), ('next_cache',), push_pop_names=None)

            def get_args_18():
                nonlocal __return_3, __return_4, __return_value_2, v
                return (_jst.Ld(__return_3), _jst.Ld(__return_4), _jst.Ld(__return_value_2), _jst.Ld(v))

            def set_args_18(__args):
                nonlocal __return_3, __return_4, __return_value_2, v
                __return_3, __return_4, __return_value_2, v = _jst.Ld(__args)

            def true_fn_17():
                nonlocal __return_3, __return_4, __return_value_2, v
                __return_3 = _jst.create_bool_as_type(_jst.Not(_jst.Ld(return_dict)), True)
                __return_value_2 = _jst.Ld(tuple)((_jst.Ld(v) for v in [_jst.Ld(hidden_states), _jst.Ld(next_cache), _jst.Ld(all_hidden_states), _jst.Ld(all_self_attns)] if _jst.Ld(v) is not None))
                return

            def false_fn_17():
                nonlocal __return_3, __return_4, __return_value_2, v
                __return_4 = _jst.create_bool_as_type(_jst.Not(_jst.Ld(return_dict)), True)
                __return_value_2 = _jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(paddleformers).transformers).model_outputs).BaseModelOutputWithPast))(last_hidden_state=_jst.Ld(hidden_states), past_key_values=_jst.Ld(next_cache), hidden_states=_jst.Ld(all_hidden_states), attentions=_jst.Ld(all_self_attns))
                return
            _jst.IfElse(_jst.Not(_jst.Ld(return_dict)), _jst.Ld(true_fn_17), _jst.Ld(false_fn_17), _jst.Ld(get_args_18), _jst.Ld(set_args_18), ('__return_3', '__return_4', '__return_value_2', 'v'), push_pop_names=None)
            return _jst.Ld(__return_value_2)
        try:
            _decoedby_add_start_docstrings_to_model_forward = _jst.Call(_jst.Ld(add_start_docstrings_to_model_forward))(_jst.Ld(_orig_forward), _jst.Ld(MINICPM_INPUTS_DOCSTRING))
        except:
            _decoedby_add_start_docstrings_to_model_forward = _jst.Call(_jst.Ld(add_start_docstrings_to_model_forward))(_jst.Ld(MINICPM_INPUTS_DOCSTRING))(_jst.Ld(_orig_forward))
        return _jst.Ld(_decoedby_add_start_docstrings_to_model_forward)(_jst.Ld(self), _jst.Ld(input_ids), _jst.Ld(attention_mask), _jst.Ld(position_ids), _jst.Ld(past_key_values), _jst.Ld(inputs_embeds), _jst.Ld(use_cache), _jst.Ld(output_attentions), _jst.Ld(output_hidden_states), _jst.Ld(return_dict))
    return forward
forward = create_forward()