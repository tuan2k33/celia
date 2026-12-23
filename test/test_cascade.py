import json
from types import SimpleNamespace

from celia.cascade import attributes, classifier_config, fixed_tracks, preprocess_config, second_models


def camera(attrs=(), fixed=None):
    return SimpleNamespace(attributes=[{"model": m, "on": on} for m, on in attrs], fixed=fixed or {})


def weights(tmp_path, name):
    folder = tmp_path / "weight" / name
    folder.mkdir(parents=True)
    (folder / "model.json").write_text(json.dumps({"batch": 16, "size": [224, 224], "attributes": [["no_helmet", "helmet"]], "input": "image",
                                                   "color": "rgb", "scale": 1 / 255, "offsets": None}))


def test_pads_are_grouped_by_the_classes_a_model_reads(tmp_path):
    weights(tmp_path, "ppe")
    weights(tmp_path, "type")
    sign = {"sign": {"class": "board", "box": (0, 0, 0.5, 0.5)}}
    cameras = [camera([("ppe", ["person"])]), camera(), camera([("ppe", ["person"]), ("type", ["car", "board"])], sign),
               camera([("ppe", ["person", "car"])])]
    classes, models = second_models(tmp_path, cameras, ["person", "car"])
    assert classes == ["person", "car", "board"]
    assert [(m["name"], m["gie"], m["groups"]) for m in models] == [("ppe", 2, [([0, 2], [0]), ([3], [0, 1])]), ("type", 3, [([2], [1, 2])])]
    text = preprocess_config(models[0], 1280, 720, "lib.so")
    assert "src-ids=0;2\n" in text and "operate-on-class-ids=0;1\n" in text and "roi-params-src-3=0;0;1280;720\n" in text
    assert "roi-params-src-1=" not in text and "offsets" not in text and "network-input-shape=16;3;224;224\n" in text
    assert not models[0]["native"]
    text = classifier_config(models[0], 15)
    assert "gie-unique-id=2\n" in text and "classifier-type=ppe\n" in text and "reinfer" not in text
    _, (shared,) = second_models(tmp_path, [camera([("ppe", ["person"])]), camera([("ppe", ["person"])])], ["person"])
    assert shared["native"] and "secondary-reinfer-interval=7\n" in classifier_config(shared, 15)
    assert "operate-on-class-ids=0\n" in classifier_config(shared, 15)


def test_attributes():
    outputs = [["no_helmet", "helmet"], ["sedan", "truck"]]
    assert attributes(outputs, 0, 1, 0.9) == {"helmet": 0.9}
    assert attributes(outputs, 0, 0, 0.9) == {"helmet": 0.1}
    assert attributes(outputs, 1, 0, 0.8) == {"sedan": 0.8}


def test_fixed_objects_are_tracks_with_negative_ids():
    cam = camera(fixed={"a": {"class": "board", "box": (0, 0, 0.5, 0.5)}, "b": {"class": "person", "box": (0.5, 0.5, 1, 1)}})
    assert fixed_tracks(cam, {1: {"helmet": 0.2}}) == [(-1, "board", 1.0, (0, 0, 0.5, 0.5)), (-2, "person", 1.0, (0.5, 0.5, 1, 1), {"helmet": 0.2})]
