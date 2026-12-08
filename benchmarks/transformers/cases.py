"""Fixed FP32 single-sample workloads for PaddleFormers compiler comparisons."""
import json
import types
from pathlib import Path

import numpy as np
import paddle
from PIL import Image
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]


@paddle.jit.not_to_static
def config_get(self, key, default=None):
    return getattr(self, key, default)


class TextForward(paddle.nn.Layer):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        return self.model(input_ids=ids, use_cache=False, return_dict=False)[0]


class GuardForward(TextForward):
    def forward(self, ids, pixels):
        return self.model(input_ids=ids, pixel_values=pixels, use_cache=False, return_dict=False)[0]


class OCRForward(TextForward):
    def forward(self, ids, pixels, grid, positions):
        return self.model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid,
                          position_ids=positions, use_cache=False, return_dict=False)[0]


def build_model(name):
    from paddleformers import transformers as pf

    if name == "llama4":
        config = pf.Llama4TextConfig.from_pretrained(str(ROOT / name / "assets"))
        config._attn_implementation = "eager"
        config.get = types.MethodType(config_get, config)
        return TextForward(pf.Llama4ForCausalLM(config))
    if name == "llama_guard4":
        from tests.transformers.llama4.test_multimodal import get_tiny_config

        config = get_tiny_config()
        config.text_config.vocab_size = 202048
        config.image_token_index = 200092
        config.text_config._attn_implementation = "eager"
        config.text_config.get = types.MethodType(config_get, config.text_config)
        return GuardForward(pf.Llama4ForConditionalGeneration(config))
    if name == "minicpm3":
        from tests.transformers.minicpm3.test_modeling import tiny_minicpm3_config

        config = tiny_minicpm3_config(vocab_size=2048, use_cache=False)
        config._attn_implementation = "eager"
        config.get = types.MethodType(config_get, config)
        return TextForward(pf.MiniCPM3ForCausalLM(config))

    from tests.transformers.paddleocr_vl.test_modeling import PaddleOCRVLModelTester

    config = PaddleOCRVLModelTester(None, vocab_size=256, image_token_id=250,
                                    vision_start_token_id=251, video_token_id=252).get_config()
    config.get = types.MethodType(config_get, config)
    config.vision_config.get = types.MethodType(config_get, config.vision_config)
    return OCRForward(pf.PaddleOCRVLForConditionalGeneration(config))


def compile_model(name, net, example):
    if name in ("llama4", "minicpm3"):
        specs = [paddle.static.InputSpec(t.shape, t.dtype) for t in example]
        return paddle.jit.to_static(net, input_spec=specs, full_graph=True, backend="CINN")
    # Image packing and scatter use data-dependent Python. Time the whole model
    # while compiling every visual encoder block and every text decoder block.
    if name == "llama_guard4":
        vision = net.model.vision_model.model.layers
        text = net.model.language_model.model.layers
    else:
        vision = net.model.visual.vision_model.encoder.layers
        text = net.model.model.layers
    for block in [*vision, *text]:
        block.forward = paddle.jit.to_static(block.forward, full_graph=True, backend="CINN")
    return net


def causal_sample(tokens, *extra):
    tokens = tokens[:65]
    pad = 65 - len(tokens)
    ids = np.array([(tokens + [0] * pad)[:-1]], dtype="int64")
    labels = np.array([tokens[1:] + [-100] * pad], dtype="int64")
    return (ids, *extra), labels


def ocr_samples():
    # Four 14x14 RGB patches make one 28x28 seven-segment digit.
    segments = [(3, 5, 6, 22), (4, 14, 21, 24), (14, 24, 21, 24),
                (23, 26, 6, 22), (14, 24, 4, 7), (4, 14, 4, 7), (12, 15, 6, 22)]
    digits = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg",
              "acdefg", "abc", "abcdefg", "abcdfg"]
    for i in range(24):
        digit = i % 10
        image = np.ones((28, 28, 3), dtype="float32")
        for segment in digits[digit]:
            y0, y1, x0, x1 = segments[ord(segment) - ord("a")]
            image[y0:y1, x0+i//10:x1+i//10] = -1
        patches = image.reshape(2, 14, 2, 14, 3).transpose(0, 2, 4, 1, 3).reshape(4, 3, 14, 14)
        ids = np.array([[1, 251, 250, 253, 16 + digit]], dtype="int64")
        positions = np.tile(np.arange(5, dtype="int64"), (3, 1, 1))
        yield (ids, patches, np.array([[1, 2, 2]], dtype="int64"), positions), np.array(
            [[-100, -100, -100, 16 + digit, 2]], dtype="int64")


def samples(name):
    if name == "paddleocr_vl":
        return list(ocr_samples())
    assets = ROOT / ("llama_guard4" if name == "llama_guard4" else "llama4")
    tokenizer = Tokenizer.from_file(str(assets / "assets/tokenizer.json"))
    if name == "llama_guard4":
        rows = []
        with np.load(assets / "data/images24.npz") as data:
            for image, label in zip(data["images"], data["labels"]):
                desc = tokenizer.encode(f"Image class ID: {int(label)}.", add_special_tokens=False).ids
                pixels = np.asarray(Image.fromarray(image).resize((28, 28)), dtype="float32") / 127.5 - 1
                rows.append(causal_sample([200092, *desc], pixels.transpose(2, 0, 1)[None]))
        return rows
    rows = [json.loads(line) for line in (assets / "data/gsm8k_24.jsonl").read_text().splitlines()]
    return [causal_sample(tokenizer.encode(r["question"] + "\n" + r["answer"],
                                          add_special_tokens=False).ids) for r in rows]
