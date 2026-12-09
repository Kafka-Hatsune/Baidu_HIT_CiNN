"""Run as a .py file: python minimal_doc_decorator.py"""
import paddle


def doc_only(*docs):
    def decorate(fn):
        return fn
    return decorate


class Model(paddle.nn.Layer):
    @doc_only("just documentation")
    def forward(self, x):
        return x + 1


if __name__ == "__main__":
    paddle.set_device("cpu")
    print("Paddle:", paddle.__version__, paddle.version.commit, flush=True)
    x = paddle.to_tensor([1.0], dtype="float32")
    model = Model()
    print("eager:", model(x).numpy().tolist(), flush=True)
    static_model = paddle.jit.to_static(model, full_graph=True)
    print("static:", static_model(x).numpy().tolist(), flush=True)
