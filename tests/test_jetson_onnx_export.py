from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.catalog import FunctionCatalog
from backend.handlers import RunContext
from backend.jetson_onnx_export import _configuration, run_jetson_onnx_export


class JetsonOnnxExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.weights = self.root / "best.pt"
        self.weights.write_bytes(b"weights")
        self.python = self.root / "python"
        self.python.touch()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _context(
        self,
        *,
        weights: Path | str | None = None,
        notify=None,
        **parameters: object,
    ) -> RunContext:
        return RunContext(
            function_id="jetson_onnx_export",
            paths={"weights_file": Path(weights or self.weights), "output_folder": self.root},
            parameters={"python_path": str(self.python), **parameters},
            report=lambda _message: None,
            notify=notify,
        )

    def test_catalog_defaults_are_jetson_static_export(self) -> None:
        item = FunctionCatalog(self.root / "functions.json").get("jetson_onnx_export")
        self.assertIsNotNone(item)
        defaults = {field["id"]: field["default"] for field in item["parameters"]}
        self.assertEqual(defaults["task_type"], "目标检测")
        self.assertEqual(defaults["model_family"], "YOLO26")
        self.assertEqual(defaults["target_platform"], "Jetson / TensorRT（NCHW）")
        self.assertEqual(defaults["imgsz"], 640)
        self.assertEqual(defaults["opset"], 12)
        weight_field = next(field for field in item["pathFields"] if field["id"] == "weights_file")
        self.assertIn("每行一个", weight_field["label"])

    def test_configuration_generates_cut_name_and_validates_imgsz(self) -> None:
        config = _configuration(self._context())
        self.assertEqual(config["output"], self.root / "best_cut.onnx")
        self.assertEqual(config["task"], "detect")
        with self.assertRaisesRegex(ValueError, "32 的整数倍"):
            _configuration(self._context(imgsz=650))

    def test_handler_moves_verified_temporary_output_to_destination(self) -> None:
        def fake_run(command: list[str], _context: RunContext) -> None:
            output = Path(command[command.index("--output") + 1])
            output.write_bytes(b"valid-onnx")

        with patch("backend.jetson_onnx_export._run_process", side_effect=fake_run):
            result = run_jetson_onnx_export(self._context())
        output = self.root / "best_cut.onnx"
        self.assertEqual(result["outputOnnx"], str(output))
        self.assertEqual(result["onnxQuantDefaults"], {"inputOnnx": str(output)})
        self.assertEqual(output.read_bytes(), b"valid-onnx")
        self.assertEqual(self.weights.read_bytes(), b"weights")

    def test_handler_exports_multiple_weights_and_returns_quantization_todos(self) -> None:
        second = self.root / "second.pt"
        second.write_bytes(b"second-weights")
        notifications: list[tuple[str, str]] = []

        def fake_run(command: list[str], _context: RunContext) -> None:
            output = Path(command[command.index("--output") + 1])
            output.write_bytes(b"valid-onnx")

        context = self._context(
            weights=f"{self.weights}\n{second}",
            notify=lambda title, message: notifications.append((title, message)),
        )
        with patch("backend.jetson_onnx_export._run_process", side_effect=fake_run):
            result = run_jetson_onnx_export(context)

        expected = [str(self.root / "best_cut.onnx"), str(self.root / "second_cut.onnx")]
        self.assertEqual(result["outputOnnxList"], expected)
        self.assertEqual(result["outputFiles"], expected)
        self.assertEqual(
            result["onnxQuantDefaultsList"],
            [{"inputOnnx": output} for output in expected],
        )
        self.assertEqual(len(notifications), 2)
        self.assertTrue(all(Path(output).read_bytes() == b"valid-onnx" for output in expected))

    def test_batch_export_rejects_single_model_output_name(self) -> None:
        second = self.root / "second.pt"
        second.write_bytes(b"weights")
        with self.assertRaisesRegex(ValueError, "批量导出时"):
            run_jetson_onnx_export(self._context(
                weights=f"{self.weights}\n{second}", output_filename="fixed.onnx"
            ))

    def test_batch_export_keeps_successes_when_one_model_fails(self) -> None:
        second = self.root / "second.pt"
        second.write_bytes(b"second-weights")
        calls = 0

        def fake_run(command: list[str], _context: RunContext) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("simulated failure")
            output = Path(command[command.index("--output") + 1])
            output.write_bytes(b"valid-onnx")

        with patch("backend.jetson_onnx_export._run_process", side_effect=fake_run):
            result = run_jetson_onnx_export(self._context(weights=f"{self.weights}\n{second}"))

        self.assertEqual(result["outputOnnxList"], [str(self.root / "second_cut.onnx")])
        self.assertEqual(len(result["failedFiles"]), 1)
        self.assertIn("成功 1 个，失败 1 个", result["message"])
        self.assertFalse((self.root / "best_cut.onnx").exists())
        self.assertTrue((self.root / "second_cut.onnx").exists())

    def test_yolov5_requires_repository_and_uses_its_export_script(self) -> None:
        with self.assertRaisesRegex(ValueError, "源码仓库目录"):
            _configuration(self._context(model_family="YOLOv5"))
        repository = self.root / "yolov5"
        (repository / "models").mkdir(parents=True)
        (repository / "export.py").write_text("# export", encoding="utf-8")
        commands: list[list[str]] = []

        def fake_run(command: list[str], _context: RunContext) -> None:
            commands.append(command)
            weights = Path(command[command.index("--weights") + 1])
            weights.with_suffix(".onnx").write_bytes(b"yolov5-onnx")

        with patch("backend.jetson_onnx_export._run_process", side_effect=fake_run):
            result = run_jetson_onnx_export(self._context(
                model_family="YOLOv5", yolov5_repo=str(repository), output_filename="v5.onnx"
            ))
        self.assertEqual(commands[0][3], str(repository / "export.py"))
        self.assertIn("--include", commands[0])
        self.assertEqual(result["modelFamily"], "YOLOv5")
        self.assertEqual((self.root / "v5.onnx").read_bytes(), b"yolov5-onnx")

class ExportProcessTests(unittest.TestCase):
    def supervise(self, code, logs, cancel=lambda: None):
        import sys
        from types import SimpleNamespace
        from backend.jetson_onnx_export import _run_process
        _run_process([sys.executable, "-u", "-c", code],
                     SimpleNamespace(report=logs.append, check_cancelled=cancel))

    def test_utf8_and_invalid_bytes_finish_and_remove_terminal_colors(self):
        import os
        logs = []
        with patch.dict(os.environ, {"PYTHONIOENCODING": "gbk"}):
            self.supervise(
                "import sys; print('正在加载：中文.pt'); "
                "sys.stdout.buffer.write(b'bad:\\xff\\n'); "
                "print('\\x1b[34mONNX export success\\x1b[0m')", logs)
        self.assertIn("正在加载：中文.pt", logs)
        self.assertTrue(any("\ufffd" in line for line in logs))
        self.assertIn("ONNX export success", logs)
        self.assertFalse(any("\x1b" in line for line in logs))

    def test_reader_failure_raises_and_stops_worker(self):
        from unittest.mock import Mock
        import backend.jetson_onnx_export as worker
        class BrokenPipe:
            def __iter__(self):
                raise OSError("pipe failure")
            def close(self):
                pass
        process = Mock(stdout=BrokenPipe())
        process.poll.return_value = None
        with patch.object(worker.subprocess, "Popen", return_value=process), patch.object(worker, "stop_worker") as stop:
            with self.assertRaisesRegex(RuntimeError, "日志读取失败.*pipe failure"):
                self.supervise("", [])
            stop.assert_called_once_with(process)

    def test_exit_error_and_cancellation_are_observable(self):
        import time
        from backend.task_manager import TaskCancelled
        with self.assertRaisesRegex(RuntimeError, "模型不兼容"):
            self.supervise("import sys; print('模型不兼容'); sys.exit(7)", [])
        started = time.monotonic()
        logs = []
        def cancel():
            if any("仍在运行" in line for line in logs) or time.monotonic() - started > 3:
                raise TaskCancelled("stop")
        with patch("backend.jetson_onnx_export.EXPORT_HEARTBEAT_SECONDS", .05):
            with self.assertRaises(TaskCancelled):
                self.supervise("import time; time.sleep(60)", logs, cancel)
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue(any("仍在运行" in line for line in logs))

    @unittest.skipIf(__import__("os").name == "nt", "Closing Windows CRT descriptors has different handle semantics")
    def test_closed_pipe_does_not_wait_forever(self):
        with patch("backend.jetson_onnx_export.EXPORT_EXIT_TIMEOUT_SECONDS", .1):
            with self.assertRaisesRegex(RuntimeError, "管道已关闭"):
                self.supervise("import os,time; os.close(1); os.close(2); time.sleep(60)", [])


if __name__ == "__main__":
    unittest.main()
