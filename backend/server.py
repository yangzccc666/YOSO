"""Dependency-free local API and static-file server."""

from __future__ import annotations

import json
import mimetypes
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from .worklog import WorkLog
from .worklog_export import export_report
from .project_workspace import ProjectConflict, ProjectWorkspace
from .catalog import FunctionCatalog
from .countdowns import Countdown, CountdownStore
from .licensing import license_store
from .app_settings import settings_store
from .overtime import OvertimeStore
from .history_summary import history_parameters
from .function_defaults import defaults_store
from .groups import GroupCatalog
from .handlers import RunContext, execute, has_handler
from .remote_inference import manager as remote_inference_manager
from .local_pt_inference import manager as local_pt_inference_manager, detect_local_model_labels
from .local_star_package import detect_plan_labels
from .package_naming import package_naming_store
from .platform_paths import platform_data_dir
from .run_history import RunHistoryStore
from .run_timing import elapsed_seconds
from .star_model_history import StarModelHistoryStore
from .inference_video_history import InferenceVideoHistoryStore
from .platform_paths import platform_config_dir
from .star_labels import detect_star_labels
from .distribution import dependency_report
from .remote_yolo_dataset import (
    forget_remote_yolo_password,
    is_remote_yolo_parameters,
    remote_yolo_credential_status,
    test_remote_yolo_connection,
)
from .remote_calib_dataset import is_remote_calib_parameters
from .task_manager import ActiveTask, TaskCancelled, manager as platform_task_manager
from .tensorrt_build_queue import TensorRTBuildQueue
from .yolo_training import (
    TrainingProfileStore,
    normalize_training_values,
    training_task_key,
    manager as yolo_training_manager,
)
from . import video_frames as _video_frames  # noqa: F401 - registers built-in handler
from . import video_clip as _video_clip  # noqa: F401 - registers built-in handler
from . import image_dedup as _image_dedup  # noqa: F401 - registers built-in handler
from . import docker_onnx_quant as _docker_onnx_quant  # noqa: F401 - registers built-in handler
from . import jetson_onnx_export as _jetson_onnx_export  # noqa: F401 - registers built-in handler
from . import yolo_dataset_split as _yolo_dataset_split  # noqa: F401 - registers built-in handler
from . import remote_calib_dataset as _remote_calib_dataset  # noqa: F401 - registers built-in handler
from . import remote_tensorrt_build as _remote_tensorrt_build  # noqa: F401 - registers built-in handler
from . import local_star_package as _local_star_package  # noqa: F401 - registers built-in handler
from . import auto_annotation as _auto_annotation  # noqa: F401
from . import negative_samples as _negative_samples  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = platform_data_dir()
project_workspace = ProjectWorkspace(DATA_DIR / "projects.sqlite3")
worklog = WorkLog(project_workspace)
overtime_store = OvertimeStore(DATA_DIR / 'overtime.json', lambda: settings_store.work_clock_payload()['settings'])
countdown_store = CountdownStore(platform_config_dir() / "countdowns.sqlite3")
catalog = FunctionCatalog(DATA_DIR / "functions.json")
group_catalog = GroupCatalog(DATA_DIR / "groups.json")
training_profile_store = TrainingProfileStore(DATA_DIR / "training_profiles.json")
run_history = RunHistoryStore(DATA_DIR / "run_history.json")
star_model_history = StarModelHistoryStore(DATA_DIR / "star_model_history.json")
inference_video_history = InferenceVideoHistoryStore(platform_config_dir() / 'inference_video_history.json')
_path_chooser: Callable[[str], list[str]] | None = None
_system_notifier: Callable[[str, str], None] | None = None
_countdown_notifier: Callable[[list[Countdown]], None] | None = None


def remember_inference_video(payload, snapshot, *, remote=False):
    try:
        inference_video_history.remember_payload(payload, remote=remote)
    except Exception as exc:
        # A preference-library failure must never kill an accepted inference session.
        snapshot['videoHistoryWarning'] = f'推理已启动，但测试视频记录保存失败：{exc}'
        print(f"[YOLO项目平台] {snapshot['videoHistoryWarning']}", file=sys.stderr)


def set_system_notifier(notifier: Callable[[str, str], None] | None) -> None:
    """Let the desktop shell display non-blocking operating-system notifications."""
    global _system_notifier
    _system_notifier = notifier


def notify_system(title: str, message: str) -> None:
    if _system_notifier is None:
        return
    try:
        _system_notifier(str(title), str(message))
    except Exception as exc:
        # Notification failures must never change processing results.
        print(f"[YOLO项目平台] 系统通知显示失败：{exc}", file=sys.stderr)


def set_countdown_notifier(notifier: Callable[[list[Countdown]], None] | None) -> None:
    global _countdown_notifier
    _countdown_notifier = notifier


def countdown_payload() -> dict[str, Any]:
    return {"timers": countdown_store.list(), "nativeNotifications": _countdown_notifier is not None}


def record_finished_run(
    task: ActiveTask,
    *,
    status: str,
    message: str,
    logs: list[str] | None = None,
    details: dict[str, str] | None = None,
    outputs: list[str] | None = None,
) -> bool:
    history_saved = False
    try:
        run_history.add(task.snapshot(), status=status, message=message, logs=logs, details=details, outputs=outputs)
        history_saved = True
    except Exception as exc:
        # A history disk error must not turn a successful data-processing run into a failure.
        print(f"[YOLO项目平台] 无法保存运行历史：{exc}", file=sys.stderr)
    # A process may report success at the same moment the user requests a
    # stop.  In that race the user's intent wins: keep the history result, but
    # do not show a misleading completion notification.
    manually_stopped = task.status == "stopping" or task.stop_event.is_set()
    if status in {"completed", "finished"} and not manually_stopped:
        notify_system(f"{task.name} 已完成", message or "任务已成功完成。")
    return history_saved


def record_trt_queue_run(task: ActiveTask, snapshot: dict[str, Any]) -> bool:
    return record_finished_run(task, status=snapshot["status"], message=snapshot["message"],
                        logs=snapshot["logs"], outputs=snapshot["outputs"],
                        details={"远程服务器": f"{snapshot['username']}@{snapshot['host']}:{snapshot['port']}",
                                 "ONNX 模型": snapshot["source"], "构建精度": snapshot["buildMode"]})


trt_build_queue = TensorRTBuildQueue(platform_task_manager, on_finished=record_trt_queue_run,
                                   storage=DATA_DIR / "tensorrt_build_queue.json",
                                   history_contains=lambda task_id: any(record["id"] == task_id for record in run_history.list()))


def enqueue_trt_request(item: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    if item.get("handlerId") != "remote.build_tensorrt":
        raise ValueError("该功能不支持 TensorRT 构建队列。")
    paths, parameters = payload.get("paths", {}), payload.get("parameters", {})
    if not isinstance(paths, dict) or not isinstance(parameters, dict):
        raise ValueError("构建队列参数格式不正确。")
    defaults = {str(field["id"]): field.get("default") for field in item.get("parameters", []) if field.get("id")}
    return trt_build_queue.enqueue(str(item["id"]), str(item["name"]),
                                   {key: Path(str(value)) for key, value in paths.items() if str(value).strip()},
                                   {**defaults, **parameters})


def finish_async_run(task: ActiveTask, snapshot: dict[str, Any], details: dict[str, str]) -> None:
    try:
        # An SSH disconnect is not the end of a detached training job.
        if snapshot.get("status") not in {"completed", "failed", "stopped"}:
            return
        result = snapshot.get("result") or {}
        outputs = [str(Path(str(result["project"])) / str(result["name"]))] if result.get("project") and result.get("name") else []
        outputs.extend(str(path) for path in result.get("outputFolders", []))
        if snapshot.get("inputMode") == "images":
            details = {**details, "图片总数": str(snapshot.get("totalImages", 0)),
                       "已保存图片": str(snapshot.get("savedImages", 0)), "读取失败": str(snapshot.get("failedImages", 0))}
        record_finished_run(
            task,
            status=str(snapshot["status"]),
            message=str(snapshot.get("error") or snapshot.get("message") or ""),
            logs=list(snapshot.get("logs") or []),
            details=details,
            outputs=outputs,
        )
    finally:
        platform_task_manager.finish(task.id)


def active_training_history_records() -> list[dict[str, Any]]:
    """Expose active training sessions alongside, but outside, the five-item finished history."""
    records: list[dict[str, Any]] = []
    terminal = {"completed", "failed", "stopped"}
    for summary in yolo_training_manager.list():
        if str(summary.get("status", "")) in terminal:
            continue
        try:
            session = yolo_training_manager.get(str(summary["id"])).snapshot()
        except (KeyError, ValueError):
            continue
        output = str(session.get("output", "")).strip()
        run_name = Path(output).name if output else str(session.get("id", ""))
        remote = bool(session.get("remote"))
        status = str(session.get("status", "running"))
        if status == "disconnected":
            state_message = "远程训练可能仍在运行，当前等待重新连接。"
        elif status == "stopping":
            state_message = "训练正在终止。"
        elif status == "starting":
            state_message = "训练正在准备启动。"
        else:
            state_message = "模型正在训练中。"
        records.append({
            "id": f"active-training-{session['id']}",
            "functionId": "yolo_model_training",
            "name": f"YOLO 训练 · {run_name}",
            "kind": "remote-training" if remote else "local",
            "status": "running",
            "startedAt": str(session.get("startedAt", "")),
            "finishedAt": "",
            "elapsedSeconds": elapsed_seconds(session.get("startedAt"), datetime.now().astimezone().isoformat()),
            "message": str(session.get("message") or state_message),
            "details": {
                "训练状态": state_message,
                "模型权重": str(session.get("model", "")),
                "训练输出": output,
                "设备": f"{session.get('host', '')} · GPU {session.get('device', '')}" if remote
                else f"本地 · GPU {session.get('device', '')}",
            },
            "outputs": [output] if output else [],
            "logs": [str(line) for line in session.get("logs", [])][-500:],
        })
    return records


def record_restored_training(snapshot: dict[str, Any]) -> None:
    """Terminal results discovered after reconnect retain the original start."""
    session_id = str(snapshot["id"])
    task = ActiveTask(id=f"training-{session_id}", function_id="yolo_model_training",
                      name=f"YOLO 训练 · {Path(str(snapshot.get('output', session_id))).name}",
                      kind="remote-training", task_key=f"training-{session_id}",
                      started_at=str(snapshot.get("startedAt", "")), started_monotonic=None)
    finish_async_run(task, snapshot, {"模型权重": str(snapshot.get("model", "")),
                                    "训练输出": str(snapshot.get("output", "")),
                                    "设备": str(snapshot.get("host", ""))})


def active_run_history_records() -> list[dict[str, Any]]:
    """Include all live functions; training sessions also survive SSH reconnects."""
    records = active_training_history_records()
    for task in platform_task_manager.active():
        if task["kind"] == "remote-training":
            continue  # Already represented by its persistent training session.
        records.append({**task, "status": "running", "finishedAt": "",
                        "message": "任务正在终止。" if task["status"] == "stopping" else "任务正在运行。",
                        "details": task.get("details", {}), "outputs": []})
    return records


def workspace_payload() -> dict[str, Any]:
    functions = catalog.list()
    for item in functions:
        item["handlerReady"] = has_handler(item.get("handlerId"))
        item["savedDefaults"] = defaults_store.get(item["id"])
    return {
        "groups": group_catalog.list_groups(),
        "functions": group_catalog.decorate(functions),
    }


def decorated_function(item: dict[str, Any]) -> dict[str, Any]:
    item["handlerReady"] = has_handler(item.get("handlerId"))
    item["savedDefaults"] = defaults_store.get(item["id"])
    return next(
        entry for entry in group_catalog.decorate([item]) if entry["id"] == item["id"]
    )


def set_path_chooser(chooser: Callable[[str], list[str]] | None) -> None:
    """Let a desktop shell provide its native file picker."""
    global _path_chooser
    _path_chooser = chooser


_tk_picker_lock = threading.Lock()


def choose_path(mode: str) -> list[str]:
    if _path_chooser is not None:
        return _path_chooser(mode)
    if not _tk_picker_lock.acquire(blocking=False):
        return []
    try:
        return _choose_tk_path(mode)
    finally:
        _tk_picker_lock.release()


def _choose_tk_path(mode: str) -> list[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if mode == "directory":
            value = filedialog.askdirectory(title="选择文件夹")
            values = [value] if value else []
        elif mode == "save_directory":
            value = filedialog.askdirectory(title="选择输出文件夹")
            values = [value] if value else []
        elif mode == "file":
            value = filedialog.askopenfilename(title="选择文件")
            values = [value] if value else []
        else:
            values = list(filedialog.askopenfilenames(title="选择一个或多个文件"))
        root.destroy()
        return values
    except Exception as exc:
        raise RuntimeError(f"无法打开系统选择窗口，请直接粘贴完整路径。原因：{exc}") from exc


def open_in_system(path_value: str) -> None:
    path = Path(path_value).expanduser().resolve()
    target = path if path.is_dir() else path.parent
    if not target.exists():
        raise ValueError("结果路径不存在。")
    if sys.platform == "win32":
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])


class AppHandler(BaseHTTPRequestHandler):
    static_dir: Path

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/license/admin"):
            self.close_connection = True
            self.send_json({"error": "普通用户版不提供此接口。"}, 404)
            return False
        allowed = {"/api/license/status", "/api/license/activate", "/api/health"}
        if path.startswith("/api/") and path not in allowed:
            status = license_store.status()
            if not status["activated"]:
                self.close_connection = True
                self.send_json({"error": status["message"], "code": "activation_required"}, 403)
                return False
        return True

    def log_message(self, format: str, *args: Any) -> None:
        # BaseHTTPRequestHandler reports access logs as (request, status, size).
        # Keep errors and actions visible while successful status polling stays quiet.
        status = str(args[1]) if len(args) >= 3 else ""
        if self.command == "GET" and self.path.startswith("/api/") and status in {"200", "204", "304"}:
            return
        print(f"[YOLO项目平台] {self.address_string()} - {format % args}")

    def send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1_000_000:
            raise ValueError("请求内容过大。")
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8")) if body else {}

    def serve_worklog(self, parsed) -> None:
        query = dict(urllib.parse.parse_qsl(parsed.query))
        try:
            if parsed.path == "/api/worklog/dates":
                self.send_json(worklog.dates(query.get("month")))
            elif parsed.path == "/api/worklog/options":
                self.send_json(worklog.options())
            elif parsed.path == "/api/worklog/day":
                self.send_json(worklog.day(query.get("date")))
            elif parsed.path in ("/api/worklog/report", "/api/worklog/export"):
                report = worklog.report(query.get("start"), query.get("end"), query.get("owner", ""))
                if parsed.path.endswith("/report"):
                    self.send_json(report)
                    return
                fmt = query.get("format", "xlsx")
                body, mime = export_report(report, fmt)
                filename = f"worklog-{report['start']}-{report['end']}.{fmt}"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_json({"error": "工时接口不存在。"}, 404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
        except ImportError:
            self.send_json({"error": "Excel 导出需要 openpyxl，请安装 requirements.txt 中的依赖，或选择 CSV。"}, 500)
        except (sqlite3.Error, OSError) as exc:
            self.send_json({"error": f"工时台账读取失败：{exc}"}, 500)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/license/status":
            self.send_json(license_store.status())
            return
        if parsed.path == "/api/health":
            self.send_json({"ok": True, "name": "YOLO项目平台"})
            return
        if parsed.path.startswith("/api/worklog/"):
            self.serve_worklog(parsed)
            return
        if parsed.path.startswith("/api/project-images/"):
            from backend import project_images
            try:
                _, _, _, project, key = parsed.path.split("/")
                path = project_images.locate(project_workspace, project, key)
                body = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/" + ("jpeg" if path.suffix == ".jpg" else path.suffix[1:]))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError, OSError) as exc:
                self.send_json({"error": str(exc)}, 404)
            return
        if parsed.path == "/api/projects" or parsed.path.startswith("/api/projects/"):
            try:
                result = (project_workspace.catalog() if parsed.path == "/api/projects"
                          else project_workspace.detail(parsed.path.split("/")[-1]))
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"error": str(exc)}, 404)
            except sqlite3.Error as exc:
                self.send_json({"error": f"项目数据库无法读取：{exc}"}, 500)
            return
        if parsed.path == "/api/dependencies":
            self.send_json(dependency_report())
            return
        if parsed.path == "/api/star-model-history":
            try:
                self.send_json({"models": star_model_history.list()})
            except Exception as exc:
                self.send_json({"error": f"无法读取历史模型：{exc}"}, 500)
            return
        if parsed.path == '/api/inference-video-history':
            try:
                self.send_json({'videos': inference_video_history.list()})
            except (ValueError, OSError) as exc:
                self.send_json({'error': str(exc)}, 400)
            return
        if parsed.path == "/api/video-frames/resources":
            self.send_json(_video_frames.resource_pool.status())
            return
        if parsed.path == "/api/workspace":
            self.send_json(workspace_payload())
            return
        if parsed.path == "/api/groups":
            self.send_json({"groups": group_catalog.list_groups()})
            return
        if parsed.path == "/api/functions":
            self.send_json({"functions": workspace_payload()["functions"]})
            return
        if parsed.path == "/api/settings":
            self.send_json(settings_store.payload())
            return
        if parsed.path == '/api/local-star-package/naming':
            query = urllib.parse.parse_qs(parsed.query)
            try:
                self.send_json(package_naming_store.payload(query.get('line', [''])[0], query.get('station', [''])[0]))
            except (ValueError, OSError) as exc:
                self.send_json({'error': str(exc)}, 400)
            return
        if parsed.path == "/api/work-clock":
            self.send_json(settings_store.work_clock_payload())
            return
        if parsed.path == "/api/countdowns":
            try:
                self.send_json(countdown_payload())
            except sqlite3.Error:
                self.send_json({"error": "无法读取本机倒计时，请重试。"}, 500)
            return
        if parsed.path == '/api/overtime':
            try:
                self.send_json(overtime_store.request())
            except (ValueError, OSError) as exc:
                self.send_json({'error': str(exc)}, 400)
            return
        if parsed.path == "/api/tasks/active":
            trt_build_queue.start_pending()
            self.send_json({"active": platform_task_manager.active()})
            return
        if parsed.path == "/api/tensorrt-build/queue":
            trt_build_queue.start_pending()
            self.send_json(trt_build_queue.snapshot())
            return
        if parsed.path == "/api/ssh/connections":
            self.send_json(remote_inference_manager.connection_history())
            return
        if parsed.path == "/api/tasks/history":
            try:
                parameters = urllib.parse.parse_qs(parsed.query)
                function_id = str(parameters.get("functionId", [""])[0]).strip()
                active_records = active_run_history_records()
                if function_id:
                    active_records = [record for record in active_records if record["functionId"] == function_id]
                    finished_records = run_history.list(function_id)
                else:
                    finished_records = run_history.list()[: run_history.LIMIT]
                finished_ids = {record["id"] for record in finished_records}
                self.send_json({"history": [*(record for record in active_records if record["id"] not in finished_ids), *finished_records]})
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                self.send_json({"error": f"读取运行历史失败：{exc}"}, 500)
            return
        if parsed.path == "/api/yolo-training/profiles":
            self.send_json(training_profile_store.payload())
            return
        if parsed.path == "/api/yolo-training/sessions":
            self.send_json({"sessions": yolo_training_manager.list()})
            return
        if parsed.path.startswith("/api/yolo-training/") and parsed.path.endswith("/status"):
            try:
                session_id = parsed.path.strip("/").split("/")[2]
                self.send_json(yolo_training_manager.get(session_id).snapshot())
            except ValueError as exc:
                self.send_json({"error": str(exc)}, 404)
            return
        if parsed.path.startswith("/api/remote-inference/"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "remote-inference"]:
                try:
                    session = remote_inference_manager.get(parts[2])
                    if parts[3] == "status":
                        self.send_json(session.snapshot())
                        return
                    if parts[3] == "stream":
                        self.serve_remote_stream(session)
                        return
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, 404)
                    return
        if parsed.path.startswith("/api/local-pt-inference/"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "local-pt-inference"]:
                try:
                    session = local_pt_inference_manager.get(parts[2])
                    if parts[3] == "status":
                        self.send_json(session.snapshot())
                        return
                    if parts[3] == "stream":
                        self.serve_remote_stream(session)
                        return
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, 404)
                    return
        if parsed.path == "/api/open":
            try:
                params = urllib.parse.parse_qs(parsed.query)
                open_in_system(params.get("path", [""])[0])
                self.send_json({"ok": True})
            except Exception as exc:
                self.send_json({"error": str(exc)}, 400)
            return
        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        try:
            if self.path.startswith("/api/project-images/"):
                from backend import project_images
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= project_images.MAX_BYTES:
                    self.close_connection = True
                    raise ValueError("单张图片大小须在 16 MB 以内。")
                self.send_json(project_images.store(project_workspace, self.path.split("/")[-1],
                                                    self.rfile.read(length)), 201)
                return
            payload = self.read_json()
            if self.path == "/api/worklog/dates":
                self.send_json(worklog.create_date(payload.get("work_date")), 201)
                return
            if self.path == "/api/worklog/day":
                try:
                    self.send_json(worklog.save(payload))
                except ProjectConflict as exc:
                    self.send_json({"error": str(exc)}, 409)
                return
            if self.path == "/api/projects/manage":
                try:
                    self.send_json(project_workspace.change(payload))
                except ProjectConflict as exc:
                    self.send_json({"error": str(exc)}, 409)
                return
            if self.path == "/api/license/activate":
                self.send_json(license_store.activate(str(payload.get("key", ""))))
                return
            if self.path == "/api/groups":
                group_catalog.create(str(payload.get("name", "")))
                self.send_json(workspace_payload(), 201)
                return
            if self.path == "/api/groups/reorder":
                group_ids = payload.get("groupIds", [])
                if not isinstance(group_ids, list):
                    raise ValueError("分组排序数据格式不正确。")
                group_catalog.reorder_groups([str(group_id) for group_id in group_ids])
                self.send_json(workspace_payload())
                return
            if self.path == "/api/functions":
                item = catalog.create(payload)
                self.send_json(decorated_function(item), 201)
                return
            if self.path == "/api/dialog":
                self.send_json({"paths": choose_path(str(payload.get("mode", "multiple")))})
                return
            if self.path == '/api/image-dedup/region-preview':
                from .image_process_dedup import preview_regions
                self.send_json(preview_regions(payload))
                return
            if self.path.startswith('/api/overtime/'):
                self.send_json(overtime_store.request(self.path.rsplit('/', 1)[-1], payload))
                return
            if self.path == "/api/countdowns":
                countdown_store.start(payload.get("note"), payload.get("durationSeconds"))
                self.send_json(countdown_payload(), 201)
                return
            if self.path == "/api/local-star-package/detect-labels":
                self.send_json(detect_plan_labels(str(payload.get("modelFile", ""))))
                return
            if self.path == "/api/remote-inference/detect-labels":
                self.send_json(detect_star_labels(str(payload.get("modelFile", ""))))
                return
            if self.path == "/api/local-pt-inference/detect-labels":
                self.send_json(detect_local_model_labels(str(payload.get("modelFile", ""))))
                return
            if self.path == "/api/jetson-onnx-export/detect-labels":
                self.send_json(_jetson_onnx_export.detect_export_labels(payload))
                return
            if self.path == "/api/tensorrt-build/queue":
                item = catalog.get(str(payload.get("functionId", "remote_tensorrt_build")))
                if item is None:
                    raise ValueError("TensorRT 构建功能不存在。")
                self.send_json(enqueue_trt_request(item, payload), 202)
                return
            if self.path == "/api/tensorrt-build/queue/pause":
                parameters = payload.get("parameters")
                if parameters is not None and not isinstance(parameters, dict):
                    raise ValueError("SSH 参数格式不正确。")
                self.send_json(trt_build_queue.set_paused(payload.get("paused"), parameters=parameters)
                               if parameters is not None else trt_build_queue.set_paused(payload.get("paused")))
                return
            if self.path == "/api/tensorrt-build/queue/discover":
                parameters = payload.get("parameters", {})
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 参数格式不正确。")
                self.send_json(trt_build_queue.discover(str(payload.get("functionId", "remote_tensorrt_build")),
                    "远程 TensorRT 引擎构建", parameters))
                return
            if self.path.startswith("/api/tensorrt-build/queue/") and self.path.endswith("/reconnect"):
                parameters = payload.get("parameters", {})
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 参数格式不正确。")
                self.send_json(trt_build_queue.reconnect(self.path.split("/")[-2], parameters))
                return
            if self.path == "/api/tensorrt-build/queue/clear":
                self.send_json(trt_build_queue.clear_waiting())
                return
            if self.path.startswith("/api/tensorrt-build/queue/") and self.path.endswith("/stop"):
                self.send_json(trt_build_queue.stop(self.path.split("/")[-2]))
                return
            if self.path == "/api/star-model-history":
                star_model_history.remember(payload.get("models"), require_files=True)
                self.send_json({"models": star_model_history.list()})
                return
            if self.path == '/api/inference-video-history':
                inference_video_history.remember(payload.get('path'), payload.get('scene'), payload.get('station'))
                self.send_json({'videos': inference_video_history.list()})
                return
            if self.path == "/api/remote-inference/test-connection":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(remote_inference_manager.test_connection(parameters))
                return
            if self.path.startswith('/api/apps/') and self.path.endswith('/launch'):
                parts = self.path.strip('/').split('/')
                if len(parts) != 4:
                    raise ValueError('外部工具启动路径不正确。')
                self.send_json(settings_store.launch(parts[2]))
                return
            if self.path == "/api/remote-inference/credential-status":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(remote_inference_manager.credential_status(parameters))
                return
            if self.path == "/api/remote-inference/forget-password":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(remote_inference_manager.forget_password(parameters))
                return
            if self.path == "/api/yolo-dataset/test-connection":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(test_remote_yolo_connection(parameters))
                return
            if self.path == "/api/yolo-dataset/credential-status":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(remote_yolo_credential_status(parameters))
                return
            if self.path == "/api/yolo-dataset/forget-password":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(forget_remote_yolo_password(parameters))
                return
            if self.path == "/api/yolo-training/profiles":
                self.send_json(training_profile_store.create(payload), 201)
                return
            if self.path == "/api/yolo-training/start":
                parameters = payload.get("parameters", payload)
                if not isinstance(parameters, dict):
                    raise ValueError("训练参数格式不正确。")
                is_remote = is_remote_yolo_parameters(parameters)
                if not is_remote:
                    raise ValueError("当前模型训练流程固定使用远程服务器，请填写并测试 SSH 连接。")
                values = normalize_training_values(parameters)
                task = platform_task_manager.start(
                    "yolo_model_training", f"YOLO 训练 · {values['run_name']} · {values['device']}", "remote-training" if is_remote else "local",
                    task_key=training_task_key(parameters),
                )
                details: dict[str, str] = {}
                try:
                    details = {
                        **history_parameters(values),
                        "数据配置": str(parameters.get("data", "")),
                        "模型权重": str(parameters.get("model", "")),
                        "训练输出": str(Path(str(parameters.get("project", ""))) / str(parameters.get("run_name", ""))) if parameters.get("project") else "",
                        "设备": str(parameters.get("remote_host", "")) if is_remote else "本地",
                        "训练计算精度": "AMP 自动混合精度" if values['amp'] else "FP32（关闭 AMP）",
                    }
                    snapshot = yolo_training_manager.start(
                        parameters,
                        on_finished=lambda finished: finish_async_run(task, finished, details),
                    )
                    session_id = str(snapshot["id"])
                    platform_task_manager.set_stop_callback(
                        task.id,
                        lambda: yolo_training_manager.stop(session_id),
                    )
                except Exception as exc:
                    record_finished_run(task, status="failed", message=str(exc), details=details)
                    platform_task_manager.finish(task.id)
                    raise
                self.send_json(snapshot, 201)
                return
            if self.path.startswith("/api/yolo-training/") and self.path.endswith("/reconnect"):
                session_id = self.path.strip("/").split("/")[2]
                parameters = payload.get("parameters", payload)
                self.send_json(yolo_training_manager.reconnect(session_id, parameters, on_finished=record_restored_training))
                return
            if self.path.startswith("/api/yolo-training/") and self.path.endswith("/stop"):
                session_id = self.path.strip("/").split("/")[2]
                parameters = payload.get("parameters")
                if parameters is not None and not isinstance(parameters, dict):
                    raise ValueError("SSH 连接参数格式不正确。")
                self.send_json(yolo_training_manager.stop(session_id, parameters=parameters, on_finished=record_restored_training)
                               if parameters is not None else yolo_training_manager.stop(session_id))
                return
            if self.path == "/api/remote-inference/start":
                task = platform_task_manager.start(
                    "remote_star_inference", "远程实时 AI 推理", "remote"
                )
                details = {}
                try:
                    paths = payload.get("paths", {})
                    parameters = payload.get("parameters", {})
                    details = {
                        **history_parameters(parameters),
                        "模型文件": str(paths.get("local_model_file", "")),
                        "视频文件": str(paths.get("local_video_file", "")),
                        "推理设备": str(parameters.get("host", "")),
                        "远端保存": str(parameters.get("save_path", "")),
                    }
                    raw_models = parameters.get('star_models', [])
                    try:
                        models = json.loads(raw_models) if isinstance(raw_models, str) else raw_models
                        if isinstance(models, list):
                            model_paths = [str(model.get('path', '')) for model in models if isinstance(model, dict) and model.get('path')]
                            if model_paths: details['模型文件'] = '\n'.join(model_paths)
                    except (ValueError, TypeError):
                        pass
                    task.history_details = dict(details)
                    snapshot = remote_inference_manager.start(
                        payload,
                        on_finished=lambda finished: finish_async_run(task, finished, details),
                    )
                    try:
                        star_model_history.remember_payload(payload)
                    except Exception as history_error:
                        # Disk/history failures must not terminate an accepted inference task.
                        snapshot["modelHistoryWarning"] = f"推理已启动，但历史模型保存失败：{history_error}"
                        print(f"[YOLO项目平台] {snapshot['modelHistoryWarning']}", file=sys.stderr)
                    remember_inference_video(payload, snapshot, remote=True)
                    session_id = str(snapshot["id"])
                    platform_task_manager.set_stop_callback(
                        task.id,
                        lambda: remote_inference_manager.stop(session_id),
                    )
                except Exception as exc:
                    record_finished_run(task, status="failed", message=str(exc), details=details)
                    platform_task_manager.finish(task.id)
                    raise
                self.send_json(snapshot, 201)
                return
            if self.path == "/api/local-pt-inference/start":
                parameters = payload.get("parameters", {})
                paths = payload.get("paths", {})
                if not isinstance(parameters, dict) or not isinstance(paths, dict):
                    raise ValueError("本地推理参数格式不正确。")
                image_mode = parameters.get("input_mode") == "图片文件夹检测"
                task = platform_task_manager.start("local_pt_inference", "本地 PT / ONNX 图片检测" if image_mode else "本地 PT / ONNX 视频检测", "local")
                source_key = "image_folder" if image_mode else "video_file"
                details = {**history_parameters(parameters), "模型文件": str(paths.get("model_file", "")), "图片文件夹" if image_mode else "视频文件": str(paths.get(source_key, "")), "保存位置": str(paths.get("output_folder", ""))}
                task.history_details = dict(details)
                try:
                    snapshot = local_pt_inference_manager.start(
                        payload, on_finished=lambda finished: finish_async_run(task, finished, details),
                    )
                    remember_inference_video(payload, snapshot)
                    session_id = str(snapshot["id"])
                    platform_task_manager.set_stop_callback(task.id, lambda: local_pt_inference_manager.stop(session_id))
                except Exception as exc:
                    record_finished_run(task, status="failed", message=str(exc), details=details)
                    platform_task_manager.finish(task.id)
                    raise
                self.send_json(snapshot, 201)
                return
            if self.path.startswith("/api/local-pt-inference/"):
                parts = self.path.strip("/").split("/")
                if len(parts) == 4:
                    session_id, action = parts[2], parts[3]
                    if action == "stop":
                        self.send_json(local_pt_inference_manager.stop(session_id))
                        return
                    if action == "seek":
                        self.send_json(local_pt_inference_manager.seek(session_id, payload.get("seconds")))
                        return
                    if action == "playback":
                        self.send_json(local_pt_inference_manager.set_paused(session_id, payload.get("paused")))
                        return
                    if action == "step":
                        self.send_json(local_pt_inference_manager.step_frame(session_id, payload.get("direction")))
                        return
            if self.path.startswith("/api/remote-inference/") and self.path.endswith("/stop"):
                session_id = self.path.strip("/").split("/")[2]
                self.send_json(remote_inference_manager.stop(session_id))
                return
            if self.path.startswith("/api/remote-inference/") and self.path.endswith("/seek"):
                session_id = self.path.strip("/").split("/")[2]
                self.send_json(remote_inference_manager.seek(session_id, payload.get("seconds")))
                return
            if self.path.startswith("/api/remote-inference/") and self.path.endswith("/playback"):
                session_id = self.path.strip("/").split("/")[2]
                self.send_json(remote_inference_manager.set_paused(session_id, payload.get("paused")))
                return
            if self.path.startswith("/api/remote-inference/") and self.path.endswith("/step"):
                session_id = self.path.strip("/").split("/")[2]
                self.send_json(remote_inference_manager.step_frame(session_id, payload.get("direction")))
                return
            if self.path.startswith("/api/tasks/") and self.path.endswith("/stop"):
                task_id = self.path.strip("/").split("/")[2]
                self.send_json({"active": platform_task_manager.stop(task_id)})
                return
            if self.path.startswith("/api/functions/") and self.path.endswith("/run"):
                item_id = self.path.split("/")[3]
                item = catalog.get(item_id)
                if not item:
                    self.send_json({"error": "功能不存在。"}, 404)
                    return
                handler_id = item.get("handlerId")
                if not has_handler(handler_id):
                    self.send_json({
                        "error": f"“{item['name']}”尚未接入处理逻辑。后续绑定处理器后即可直接运行。",
                        "code": "handler_not_bound",
                    }, 409)
                    return
                is_remote_yolo = (
                    handler_id == "yolo.split_dataset"
                    and is_remote_yolo_parameters(payload.get("parameters", {}))
                )
                parameters = payload.get("parameters", {})
                is_remote_calib = handler_id == "calib.select_dataset" and is_remote_calib_parameters(parameters)
                is_remote_annotation = handler_id == "dataset.auto_annotate" and parameters.get("annotation_mode") == "远程 STAR 标注"
                is_remote_trt = handler_id == "remote.build_tensorrt"
                if is_remote_trt and str(parameters.get("operation") or "构建 TensorRT 引擎") == "构建 TensorRT 引擎":
                    queued = enqueue_trt_request(item, payload)
                    self.send_json({"ok": True, "messages": [queued["message"]],
                                    "result": {"background": True, "queued": True, "message": queued["message"]}}, 202)
                    return
                is_video_frames = handler_id == _video_frames.HANDLER_ID
                path_values = {
                    key: PurePosixPath(value.strip()) if is_remote_yolo else Path(value).expanduser()
                    for key, value in payload.get("paths", {}).items()
                    if str(value).strip() and not (is_video_frames and key in {"video_folder", "video_file"})
                }
                messages: list[str] = []
                run_parameters = {
                    **{str(parameter.get("id")): parameter.get("default") for parameter in item.get("parameters", []) if parameter.get("id")},
                    **dict(parameters),
                }
                task_name = str(item["name"])
                if is_video_frames:
                    folders = _video_frames.normalize_video_folder_paths(payload.get("paths", {}).get("video_folder", ""))
                    run_parameters["_video_folder_paths"] = [str(folder) for folder in folders]
                    files = _video_frames.normalize_video_paths(payload.get("paths", {}).get("video_file", ""))
                    run_parameters["_video_file_paths"] = [str(video) for video in files]
                    if files:
                        path_values["video_file"] = files[0]
                    if folders:
                        path_values["video_folder"] = folders[0]
                    source = path_values.get("video_file") or path_values.get("video_folder")
                    source_name = source.name if source else "未选择视频"
                    if len(folders) + len(files) > 1:
                        source_name = " + ".join(label for count, label in (
                            (len(folders), f"{len(folders)} 个文件夹"), (len(files), f"{len(files)} 个视频")
                        ) if count)
                    task_name += f" · {source_name} · {run_parameters.get('scene_code') or '按视频名命名'}"
                task = platform_task_manager.start(
                    item_id, task_name,
                    "remote-build" if is_remote_trt else "remote" if is_remote_yolo or is_remote_calib or is_remote_annotation else "local",
                    task_key=_video_frames.video_frame_task_key(item_id, path_values, run_parameters) if is_video_frames else None,
                )
                details = {
                    ("STAR 模型" if is_remote_annotation and field.get("id") == "weights_file" else str(field["label"])): str(payload.get("paths", {}).get(field["id"], ""))
                    for field in item.get("pathFields", [])
                    if field.get("id")
                }
                details.update(history_parameters(run_parameters))
                if handler_id == "dataset.auto_annotate":
                    details["自动标注模式"] = str(run_parameters.get("annotation_mode", "本地 PT 标注"))
                    if is_remote_annotation:
                        details["执行位置"] = f"{parameters.get('remote_username', '')}@{parameters.get('remote_host', '')}"
                if handler_id == 'model.export_jetson_onnx':
                    details['ONNX 导出精度'] = 'FP32（未量化）'
                    details['后续部署精度'] = str(run_parameters.get('deployment_precision') or 'INT8')
                if handler_id == "calib.select_dataset":
                    details.update({
                        "图片目录": str(parameters.get("image_dirs", "")),
                        "输出目录": str(parameters.get("output_dir", "")),
                        "执行位置": f"{parameters.get('remote_username', '')}@{parameters.get('remote_host', '')}" if is_remote_calib else "本机",
                    })
                elif is_remote_yolo:
                    details["远程服务器"] = str(payload.get("parameters", {}).get("remote_host", ""))
                elif is_remote_trt:
                    parameters = payload.get("parameters", {})
                    details["远程服务器"] = f"{parameters.get('username', '')}@{parameters.get('host', '')}:{parameters.get('port', 22)}"
                    raw_onnx_files = str(parameters.get("onnx_files", ""))
                    try:
                        onnx_files = json.loads(raw_onnx_files) if raw_onnx_files.strip().startswith("[") else raw_onnx_files.splitlines()
                    except json.JSONDecodeError:
                        onnx_files = []
                    if isinstance(onnx_files, list) and onnx_files:
                        normalized_onnx_files = [str(path).strip() for path in onnx_files if str(path).strip()]
                        details["ONNX 模型"] = "\n".join(normalized_onnx_files)
                        details["模型数量"] = str(len(normalized_onnx_files))
                if is_video_frames:
                    details['图片保存方式'] = str(run_parameters.get('output_layout', _video_frames.OUTPUT_BY_SOURCE))
                task.history_details = dict(details)
                if is_video_frames:
                    def background_frames() -> None:
                        status = "failed"
                        message = ""
                        outputs: list[str] = []
                        def report(message: str) -> None:
                            messages.append(message)
                            del messages[:-500]
                            task.add_log(message)
                        try:
                            result = execute(str(handler_id), RunContext(
                                function_id=item_id, paths=path_values, parameters=run_parameters,
                                report=report, stop_event=task.stop_event, notify=notify_system,
                            ))
                            status = "completed"
                            message = str(result.get("message", "抽帧完成。"))
                            outputs = list(result.get("outputFolders", []))
                        except TaskCancelled as exc:
                            status = "stopped"
                            message = str(exc)
                        except Exception as exc:
                            message = str(exc)
                        finally:
                            report(message)
                            record_finished_run(task, status=status, message=message, logs=messages, details=details, outputs=outputs)
                            platform_task_manager.finish(task.id)
                    try:
                        threading.Thread(target=background_frames, name=f"video-batch-{task.id}", daemon=True).start()
                    except Exception:
                        platform_task_manager.finish(task.id)
                        raise
                    self.send_json({"ok": True, "task": task.snapshot(), "messages": [f"抽帧任务已提交：{task.name}"],
                                    "result": {"background": True, "message": "任务已在后台运行，可继续提交其他视频或查看独立任务日志。"}}, 202)
                    return
                status = "failed"
                message = ""
                outputs: list[str] = []
                try:
                    def report(message: str) -> None:
                        messages.append(message)
                        task.add_log(message)

                    result = execute(str(handler_id), RunContext(
                        function_id=item_id,
                        paths=path_values,
                        parameters=run_parameters,
                        report=report,
                        stop_event=task.stop_event,
                        notify=notify_system,
                    ))
                    status = "completed"
                    message = str(result.get("message", "处理完成。"))
                    outputs = list(dict.fromkeys(
                        str(path)
                        for path in [*result.get("outputFiles", []), *result.get("outputFolders", [])]
                    ))
                except TaskCancelled as exc:
                    status = "stopped"
                    message = str(exc)
                    self.send_json({
                        "error": str(exc),
                        "code": "task_cancelled",
                        "messages": messages,
                    }, 409)
                    return
                except Exception as exc:
                    message = str(exc)
                    self.send_json({"error": message, "messages": messages[-500:]},
                                   400 if isinstance(exc, (ValueError, RuntimeError)) else 500)
                    return
                finally:
                    record_finished_run(task, status=status, message=message, logs=messages, details=details, outputs=outputs)
                    platform_task_manager.finish(task.id)
                self.send_json({"ok": True, "result": result, "messages": messages})
                return
            if self.path.startswith("/api/functions/") and self.path.endswith("/move"):
                item_id = self.path.split("/")[3]
                group_id = payload.get("groupId")
                group_catalog.move_function(
                    item_id,
                    str(group_id) if group_id is not None else None,
                    catalog.list(),
                    payload.get("position"),
                )
                self.send_json(workspace_payload())
                return
            self.send_json({"error": "接口不存在"}, 404)
        except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": f"服务异常：{exc}"}, 500)

    def modify_work_date(self, parsed, revision, target=None) -> None:
        try:
            self.send_json(worklog.change_date(parsed.path.rsplit("/", 1)[-1], revision, target=target))
        except ProjectConflict as exc:
            self.send_json({"error": str(exc)}, 409)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)

    def do_PUT(self) -> None:
        try:
            payload = self.read_json()
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/worklog/dates/"):
                self.modify_work_date(parsed, payload.get("revision"), payload.get("target") or "")
                return
            if self.path == "/api/work-clock":
                try:
                    self.send_json(settings_store.update_work_clock(payload))
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, 400)
                return
            if self.path == "/api/settings":
                self.send_json(settings_store.update(payload))
                return
            if self.path.startswith("/api/functions/") and self.path.endswith("/defaults"):
                item_id = self.path.split("/")[3]
                item = catalog.get(item_id)
                if item is None:
                    self.send_json({"error": "功能不存在。"}, 404)
                    return
                try:
                    defaults_store.save(item, payload)
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, 400)
                    return
                self.send_json(decorated_function(item))
                return
            if self.path.startswith("/api/groups/"):
                group_id = self.path.rsplit("/", 1)[-1]
                group_catalog.rename(group_id, str(payload.get("name", "")))
                self.send_json(workspace_payload())
                return
            if self.path.startswith("/api/yolo-training/profiles/"):
                profile_id = self.path.rsplit("/", 1)[-1]
                self.send_json(training_profile_store.update(profile_id, payload))
                return
            if self.path.startswith("/api/functions/"):
                item_id = self.path.rsplit("/", 1)[-1]
                item = catalog.update(item_id, payload)
                self.send_json(decorated_function(item))
                return
            self.send_json({"error": "接口不存在"}, 404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 404)
        except Exception as exc:
            self.send_json({"error": f"服务异常：{exc}"}, 500)

    def do_DELETE(self) -> None:
        try:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/worklog/dates/"):
                revision = dict(urllib.parse.parse_qsl(parsed.query)).get("revision", "")
                self.modify_work_date(parsed, int(revision) if revision.isascii() and revision.isdigit() else None)
                return
            if parsed.path.startswith("/api/countdowns/"):
                countdown_store.remove(parsed.path.rsplit("/", 1)[-1])
                self.send_json(countdown_payload())
                return
            if parsed.path.startswith("/api/tensorrt-build/queue/"):
                entry_id = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1])
                forget = urllib.parse.parse_qs(parsed.query).get("forget") == ["true"]
                self.send_json(trt_build_queue.remove(entry_id, forget=True) if forget else trt_build_queue.remove(entry_id))
                return
            if parsed.path.startswith("/api/star-model-history/"):
                record_id = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1]).strip()
                star_model_history.delete(record_id)
                self.send_json({"ok": True})
                return
            if parsed.path.startswith('/api/inference-video-history/'):
                inference_video_history.delete(urllib.parse.unquote(parsed.path.rsplit('/', 1)[-1]))
                self.send_json({'ok': True})
                return
            if parsed.path.startswith("/api/tasks/history/"):
                record_id = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1]).strip()
                run_history.delete(record_id)
                self.send_json({"ok": True})
                return
            if self.path.startswith("/api/yolo-training/sessions/"):
                session_id = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1])
                forget = urllib.parse.parse_qs(parsed.query).get("forget") == ["true"]
                yolo_training_manager.delete(session_id, forget=True) if forget else yolo_training_manager.delete(session_id)
                self.send_json({"ok": True})
                return
            if self.path.startswith("/api/groups/"):
                group_id = self.path.rsplit("/", 1)[-1]
                group_catalog.delete(group_id, catalog.list())
                self.send_json(workspace_payload())
                return
            if self.path.startswith("/api/yolo-training/profiles/"):
                profile_id = self.path.rsplit("/", 1)[-1]
                training_profile_store.delete(profile_id)
                self.send_json({"ok": True})
                return
            if self.path.startswith("/api/functions/"):
                item_id = self.path.rsplit("/", 1)[-1]
                catalog.delete(item_id)
                group_catalog.remove_function(item_id)
                self.send_json({"ok": True})
                return
            self.send_json({"error": "接口不存在"}, 404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 404)
        except Exception as exc:
            self.send_json({"error": f"服务异常：{exc}"}, 500)

    def serve_static(self, url_path: str) -> None:
        relative = url_path.lstrip("/") or "index.html"
        requested = (self.static_dir / relative).resolve()
        try:
            requested.relative_to(self.static_dir.resolve())
        except ValueError:
            self.send_error(403)
            return
        if not requested.exists() or not requested.is_file():
            requested = self.static_dir / "index.html"
        if not requested.exists():
            self.send_error(404, "界面尚未构建")
            return
        body = requested.read_bytes()
        mime = mimetypes.guess_type(str(requested))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{mime}; charset=utf-8" if mime.startswith("text/") else mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_remote_stream(self, session: Any) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=yoloframe")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()
        version = 0
        try:
            while True:
                next_version, frame, status = session.wait_for_frame(version, timeout=1.0)
                if frame is not None and next_version != version:
                    version = next_version
                    self.wfile.write(b"--yoloframe\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                if status in {"completed", "stopped", "failed"} and next_version == version:
                    break
        except (BrokenPipeError, ConnectionResetError):
            return


class AppServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    _next_countdown_check = 0.0
    _last_overdue: tuple[Countdown, ...] | None = None

    def service_actions(self) -> None:
        super().service_actions()
        now = time.monotonic()
        notifier = _countdown_notifier
        if notifier is None or now < self._next_countdown_check:
            return
        self._next_countdown_check = now + 0.5
        try:
            overdue = countdown_store.list(overdue=True)
        except (sqlite3.Error, OSError):
            self._next_countdown_check = now + 2
            return
        snapshot = tuple(overdue)
        if snapshot != self._last_overdue:
            try:
                notifier(overdue)
            except RuntimeError as exc:
                print(f"[YOLO项目平台] 倒计时提醒显示失败：{exc}", file=sys.stderr)
                self._next_countdown_check = now + 2
                return
            self._last_overdue = snapshot

    def server_close(self) -> None:
        trt_build_queue.close()
        platform_task_manager.stop_all()
        remote_inference_manager.stop_all()
        local_pt_inference_manager.stop_all()
        yolo_training_manager.stop_all()
        super().server_close()


def create_server(port: int = 8765, static_dir: Path | None = None) -> ThreadingHTTPServer:
    AppHandler.static_dir = (static_dir or ROOT / "frontend" / "dist").resolve()
    return AppServer(("127.0.0.1", port), AppHandler)


def serve(port: int = 8765, static_dir: Path | None = None) -> None:
    server = create_server(port=port, static_dir=static_dir)
    server.serve_forever()


if __name__ == "__main__":
    serve()
