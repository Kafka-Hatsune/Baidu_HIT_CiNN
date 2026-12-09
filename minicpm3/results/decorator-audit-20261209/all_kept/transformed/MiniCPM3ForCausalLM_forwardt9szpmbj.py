import paddle
from paddle import Tensor
import paddle.base as base
import paddle.jit.dy2static as _jst
from typing import *
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
def create_forward():

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None):

        def _orig_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None):
            valid_mask = _jst.UndefinedVar('valid_mask')
            shift_logits = _jst.UndefinedVar('shift_logits')
            shift_labels = _jst.UndefinedVar('shift_labels')
            output = _jst.UndefinedVar('output')
            loss_fct = _jst.UndefinedVar('loss_fct')
            __return_2 = False
            __return_1 = False
            __return_value_1 = None
            '\n    Args:\n        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):\n            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,\n            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored\n            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.\n\n    Returns:\n\n    Example:\n\n    ```python\n    >>> from transformers import AutoTokenizer, MiniCPMForCausalLM\n\n    >>> model = MiniCPMForCausalLM.from_pretrained(PATH_TO_CONVERTED_WEIGHTS)\n    >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)\n\n    >>> prompt = "Hey, are you conscious? Can you talk to me?"\n    >>> inputs = tokenizer(prompt, return_tensors="pd")\n\n    >>> # Generate\n    >>> generate_ids = model.generate(inputs.input_ids, max_length=30)\n    >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]\n    "Hey, are you conscious? Can you talk to me?\\nI\'m not conscious, but I can talk to you."\n    ```'
            output_attentions = _jst.IfElse(_jst.Ld(output_attentions) is not None, lambda: _jst.Ld(output_attentions), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).output_attentions), lambda: None, lambda args: None, None, push_pop_names=None)
            output_hidden_states = _jst.IfElse(_jst.Ld(output_hidden_states) is not None, lambda: _jst.Ld(output_hidden_states), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).output_hidden_states), lambda: None, lambda args: None, None, push_pop_names=None)
            return_dict = _jst.IfElse(_jst.Ld(return_dict) is not None, lambda: _jst.Ld(return_dict), lambda: _jst.Ld(_jst.Ld(_jst.Ld(self).config).use_return_dict), lambda: None, lambda args: None, None, push_pop_names=None)
            outputs = _jst.Call(_jst.Ld(_jst.Ld(self).model))(input_ids=_jst.Ld(input_ids), attention_mask=_jst.Ld(attention_mask), position_ids=_jst.Ld(position_ids), past_key_values=_jst.Ld(past_key_values), inputs_embeds=_jst.Ld(inputs_embeds), use_cache=_jst.Ld(use_cache), output_attentions=_jst.Ld(output_attentions), output_hidden_states=_jst.Ld(output_hidden_states), return_dict=_jst.Ld(return_dict))
            hidden_states = _jst.Ld(_jst.Ld(outputs)[0])
            logits = _jst.Call(_jst.Ld(_jst.Ld(self).lm_head))(_jst.Ld(hidden_states) / (_jst.Ld(_jst.Ld(_jst.Ld(self).config).hidden_size) / _jst.Ld(_jst.Ld(_jst.Ld(self).config).dim_model_base)))
            logits = _jst.Call(_jst.Ld(_jst.Ld(logits).float))()
            loss = None

            def get_args_0():
                nonlocal loss, loss_fct, shift_labels, shift_logits, valid_mask
                return (_jst.Ld(loss), _jst.Ld(loss_fct), _jst.Ld(shift_labels), _jst.Ld(shift_logits), _jst.Ld(valid_mask))

            def set_args_0(__args):
                nonlocal loss, loss_fct, shift_labels, shift_logits, valid_mask
                loss, loss_fct, shift_labels, shift_logits, valid_mask = _jst.Ld(__args)

            def true_fn_0():
                nonlocal loss, loss_fct, shift_labels, shift_logits, valid_mask
                shift_logits = _jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(logits)[..., :-1, :]).contiguous))()
                shift_labels = _jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(labels)[..., 1:]).contiguous))()
                loss_fct = _jst.Ld(_jst.Ld(_jst.Ld(paddle).nn).CrossEntropyLoss)(reduction='none')
                shift_logits = _jst.Call(_jst.Ld(_jst.Ld(shift_logits).view))(-1, _jst.Ld(_jst.Ld(_jst.Ld(self).config).vocab_size))
                shift_labels = _jst.Call(_jst.Ld(_jst.Ld(shift_labels).view))(-1)
                shift_labels = _jst.Call(_jst.Ld(_jst.Ld(shift_labels).to))(_jst.Ld(_jst.Ld(shift_logits).device))
                loss = _jst.Call(_jst.Ld(loss_fct))(_jst.Ld(shift_logits), _jst.Ld(shift_labels))
                valid_mask = _jst.Ld(shift_labels) != -100
                loss = _jst.Ld(_jst.Ld(paddle).where)(_jst.Ld(valid_mask), _jst.Ld(loss), _jst.Ld(_jst.Ld(paddle).zeros_like)(_jst.Ld(loss)))
                loss = _jst.Call(_jst.Ld(_jst.Ld(loss).sum))() / _jst.Call(_jst.Ld(_jst.Call(_jst.Ld(_jst.Call(_jst.Ld(_jst.Ld(valid_mask).astype))(_jst.Ld(_jst.Ld(loss).dtype)).sum))().clip))(min=1)
                return

            def false_fn_0():
                nonlocal loss, loss_fct, shift_labels, shift_logits, valid_mask
                return
            _jst.IfElse(_jst.Ld(labels) is not None, _jst.Ld(true_fn_0), _jst.Ld(false_fn_0), _jst.Ld(get_args_0), _jst.Ld(set_args_0), ('loss', 'loss_fct', 'shift_labels', 'shift_logits', 'valid_mask'), push_pop_names=None)

            def get_args_1():
                nonlocal __return_1, __return_2, __return_value_1, output
                return (_jst.Ld(__return_1), _jst.Ld(__return_2), _jst.Ld(__return_value_1), _jst.Ld(output))

            def set_args_1(__args):
                nonlocal __return_1, __return_2, __return_value_1, output
                __return_1, __return_2, __return_value_1, output = _jst.Ld(__args)

            def true_fn_1():
                nonlocal __return_1, __return_2, __return_value_1, output
                output = (_jst.Ld(logits),) + _jst.Ld(_jst.Ld(outputs)[1:])
                __return_1 = _jst.create_bool_as_type(_jst.Not(_jst.Ld(return_dict)), True)
                __return_value_1 = _jst.IfElse(_jst.Ld(loss) is not None, lambda: (_jst.Ld(loss),) + _jst.Ld(output), lambda: _jst.Ld(output), lambda: None, lambda args: None, None, push_pop_names=None)
                return

            def false_fn_1():
                nonlocal __return_1, __return_2, __return_value_1, output
                __return_2 = _jst.create_bool_as_type(_jst.Not(_jst.Ld(return_dict)), True)
                __return_value_1 = _jst.Call(_jst.Ld(_jst.Ld(_jst.Ld(_jst.Ld(paddleformers).transformers).model_outputs).CausalLMOutputWithPast))(loss=_jst.Ld(loss), logits=_jst.Ld(logits), past_key_values=_jst.Ld(_jst.Ld(outputs).past_key_values), hidden_states=_jst.Ld(_jst.Ld(outputs).hidden_states), attentions=_jst.Ld(_jst.Ld(outputs).attentions))
                return
            _jst.IfElse(_jst.Not(_jst.Ld(return_dict)), _jst.Ld(true_fn_1), _jst.Ld(false_fn_1), _jst.Ld(get_args_1), _jst.Ld(set_args_1), ('__return_1', '__return_2', '__return_value_1', 'output'), push_pop_names=None)
            return _jst.Ld(__return_value_1)
        try:
            _decoedby_replace_return_docstrings = _jst.Call(_jst.Ld(replace_return_docstrings))(_jst.Ld(_orig_forward), output_type=_jst.Ld(CausalLMOutputWithPast), config_class=_jst.Ld(_CONFIG_FOR_DOC))
        except:
            _decoedby_replace_return_docstrings = _jst.Call(_jst.Ld(replace_return_docstrings))(output_type=_jst.Ld(CausalLMOutputWithPast), config_class=_jst.Ld(_CONFIG_FOR_DOC))(_jst.Ld(_orig_forward))
        try:
            _decoedby_add_start_docstrings_to_model_forward = _jst.Call(_jst.Ld(add_start_docstrings_to_model_forward))(_jst.Ld(_decoedby_replace_return_docstrings), _jst.Ld(MINICPM_INPUTS_DOCSTRING))
        except:
            _decoedby_add_start_docstrings_to_model_forward = _jst.Call(_jst.Ld(add_start_docstrings_to_model_forward))(_jst.Ld(MINICPM_INPUTS_DOCSTRING))(_jst.Ld(_decoedby_replace_return_docstrings))
        return _jst.Ld(_decoedby_add_start_docstrings_to_model_forward)(_jst.Ld(self), _jst.Ld(input_ids), _jst.Ld(attention_mask), _jst.Ld(position_ids), _jst.Ld(past_key_values), _jst.Ld(inputs_embeds), _jst.Ld(labels), _jst.Ld(use_cache), _jst.Ld(output_attentions), _jst.Ld(output_hidden_states), _jst.Ld(return_dict))
    return forward
forward = create_forward()