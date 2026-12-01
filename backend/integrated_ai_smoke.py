"""Offline checks against the same subprocess entry points used by the desktop."""
from pathlib import Path
import json
import os
import sys
import tempfile


def main():
    with tempfile.TemporaryDirectory(prefix="yolo-integrated-") as temporary:
        folder = Path(temporary)
        os.environ.update(
            YOLO_CONFIG_DIR=str(folder / "settings"), YOLO_AUTOINSTALL="false",
        )
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch
        import torchvision
        from PIL import Image
        from ultralytics import YOLO
        from .handlers import RunContext
        from .local_pt_inference import detect_local_model_labels, _find_yolo_python
        from .jetson_onnx_export import _run_process, run_jetson_onnx_export
        from .worker_runtime import worker_command

        assert _find_yolo_python() == Path(sys.executable).resolve(), "AI runtime selected an external Python"
        if getattr(sys, "frozen", False):
            import ultralytics
            runtime_root = (Path(sys.executable).resolve().parents[1] if sys.platform == "darwin"
                            else Path(sys._MEIPASS).resolve())
            for module in (torch, torchvision, onnx, ort, ultralytics):
                assert Path(module.__file__).resolve().is_relative_to(runtime_root), f"External library: {module.__name__} at {module.__file__}"
        torch.set_num_threads(2)
        image = folder / "sample.png"
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(image)
        weights = folder / "test.pt"
        model = YOLO("yolo26n.yaml")
        model.save(weights)
        result = model.predict(str(image), imgsz=64, device="cpu", verbose=False, conf=0.99)
        assert len(result) == 1, "PT inference failed"
        assert detect_local_model_labels(str(weights))["labels"], "PT names missing"
        print("AI_SMOKE: PT prediction and packaged metadata worker passed", flush=True)

        config = dict(folder=str(folder), weights=str(weights), recursive=False, existing="跳过",
                      classes=[], conf=0.99, iou=0.7, imgsz=64, device="cpu", empty_xml=True)
        configuration = folder / "annotation.json"
        configuration.write_text(json.dumps(config), encoding="utf-8")
        context = RunContext("smoke", {}, {}, lambda text: print(text, flush=True))
        _run_process(worker_command(Path(sys.executable),
                     Path(__file__).with_name("auto_annotation_worker.py"), [str(configuration)]), context)
        assert image.with_suffix(".xml").is_file(), "Annotation worker did not save XML"
        print("AI_SMOKE: packaged annotation worker passed", flush=True)

        export = run_jetson_onnx_export(RunContext("smoke", {"weights_file": weights},
            {"python_path": sys.executable, "imgsz": 64, "opset": 12}, lambda text: print(text, flush=True)))
        output = Path(export["outputOnnx"])
        onnx.checker.check_model(onnx.load(str(output)))
        session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        tensors = session.run(None, {session.get_inputs()[0].name: np.zeros((1,3,64,64), dtype=np.float32)})
        assert len(tensors) == 6, "YOLO26 raw-head outputs missing"
        assert all(np.isfinite(tensor).all() for tensor in tensors), "Non-finite ONNX prediction"
        print("AI_SMOKE: packaged ONNX export and CPU prediction passed", flush=True)
        print(json.dumps({"torch": torch.__version__, "torchvision": torchvision.__version__,
                          "onnx": onnx.__version__, "onnxruntime": ort.__version__}), flush=True)


if __name__ == "__main__":
    main()
