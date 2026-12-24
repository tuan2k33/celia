import numpy as np, onnx, pytest
from onnx import TensorProto as T, helper as h, numpy_helper as nh

ort = pytest.importorskip("onnxruntime")
export = pytest.importorskip("export")

SCALES = np.array([1, 1, 2, 2], np.float32)


def floats(name, value):
    return nh.from_array(np.array(value, np.float32), name)


def tiny(tmp_path, nodes, initializers, opset=13):
    """image -> the nodes under test, which make `up` -> pooled, weighted, softmax"""
    tail = [h.make_node("GlobalAveragePool", ["up"], ["pooled"]), h.make_node("Flatten", ["pooled"], ["flat"]),
            h.make_node("Mul", ["flat", "weight"], ["scaled"]), h.make_node("Softmax", ["scaled"], ["probs"], axis=1)]
    graph = h.make_graph(list(nodes) + tail, "tiny", [h.make_tensor_value_info("image", T.FLOAT, ["B", 3, 4, 4])],
                         [h.make_tensor_value_info("probs", T.FLOAT, ["B", 3])], [*initializers, floats("weight", [1, 2, 3])])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=8), tmp_path / "model.onnx")
    return tmp_path / "model.onnx"


def resize(inputs):
    return h.make_node("Resize", inputs, ["up"], mode="nearest")


CASES = {
    "resize scales": ([resize(["image", "", "scales"])], [floats("scales", SCALES)], 13),
    "resize roi and scales": ([resize(["image", "roi", "scales"])], [floats("roi", [0] * 4 + [1] * 4), floats("scales", SCALES)], 13),
    "resize sizes": ([resize(["image", "", "", "sizes"])], [nh.from_array(np.array([1, 3, 8, 8], np.int64), "sizes")], 13),
    "resize scales computed": ([h.make_node("Constant", [], ["raw"], value=floats("raw_value", SCALES)), h.make_node("Cast", ["raw"], ["scales"], to=T.FLOAT),
                                resize(["image", "", "scales"])], [], 13),
    "upsample": ([h.make_node("Upsample", ["image", "scales"], ["up"], mode="nearest")], [floats("scales", SCALES)], 9),
}


def run(path, image):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": image})[0]


@pytest.mark.parametrize("case", CASES)
def test_half_keeps_what_must_stay_float32(tmp_path, case):
    nodes, initializers, opset = CASES[case]
    src = tiny(tmp_path, nodes, initializers, opset)
    name, size, outputs = export.half(src, tmp_path / "half.onnx")
    assert (name, size, outputs) == ("image", [3, 4, 4], 1)
    model = onnx.load(tmp_path / "half.onnx")
    onnx.checker.check_model(model)
    assert {t.name: t.data_type for t in model.graph.initializer}["weight"] == T.FLOAT16
    image = np.random.default_rng(0).random((2, 3, 4, 4), np.float32)
    out = run(tmp_path / "half.onnx", image)
    assert out.dtype == np.float32
    assert np.allclose(out, run(src, image), atol=1e-3)


def test_dfine_is_exported_at_the_size_it_was_trained_at():
    assert export.network_size(None, True) == (640, 640)
    assert export.network_size(None, False) == (384, 640)
    assert export.network_size([480, 480], True) == [480, 480]


def test_expose_adds_the_output_of_a_node(tmp_path):
    path = tiny(tmp_path, [h.make_node("Mul", ["image", "two"], ["up"], name="/block/Mul")], [floats("two", 2)])
    export.expose(path, "/block/Mul")
    onnx.checker.check_model(str(path))
    image = np.random.default_rng(0).random((2, 3, 4, 4), np.float32)
    probs, up = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": image})
    assert np.allclose(up, image * 2)
    with pytest.raises(ValueError):
        export.expose(path, "/block/Add")
