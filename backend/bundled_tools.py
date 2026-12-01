"""Resolve platform-native tools shipped beside the desktop application."""
from pathlib import Path
import platform
import sys


def tool_platform() -> str:
    machine = platform.machine().lower()
    architecture = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    return f"{system}-{architecture}"


def bundled_package_tool() -> Path | None:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    name = "package_tool.exe" if sys.platform == "win32" else "package_tool"
    candidate = root / "vendor" / "star" / tool_platform() / name
    return candidate if candidate.is_file() else None


def prepare_package_tool(source: Path) -> Path:
    """Run bundled tools from a writable cache instead of the install directory."""
    import hashlib
    import os
    import shutil
    import tempfile
    from .platform_paths import platform_data_dir

    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    folder = platform_data_dir() / "native-tools" / "star" / fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / source.name
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == fingerprint:
        return destination
    descriptor, temporary = tempfile.mkstemp(dir=folder, prefix=".tool-")
    os.close(descriptor)
    staged = Path(temporary)
    try:
        shutil.copy2(source, staged)
        staged.chmod(staged.stat().st_mode | 0o700)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination
