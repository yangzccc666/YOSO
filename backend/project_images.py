"""Images referenced inline by project ledger text."""
import io
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

MAX_BYTES = 16 * 1024 * 1024
FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}


def store(workspace, project, body):
    try:
        with Image.open(io.BytesIO(body)) as image:
            suffix = FORMATS.get(image.format)
            if not suffix or image.width * image.height > 50_000_000:
                raise ValueError("请选择不超过 5000 万像素的 PNG、JPEG 或 WebP 图片。")
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏或格式不受支持。") from exc
    key = uuid4().hex
    with workspace.connection(write=True) as db:
        workspace._nodes(db, project)
        roots = []
        for row in db.execute("SELECT data FROM records WHERE node=? AND kind='asset' ORDER BY rowid", (project,)):
            asset = json.loads(row["data"])
            if asset.get("type") == "项目根目录" and asset.get("path") and asset.get("environment") in ("", "本地", "本地工作站", None):
                roots.append(Path(asset["path"]).expanduser())
        if len(roots) != 1 or not roots[0].is_absolute() or not roots[0].is_dir():
            raise ValueError("请在整个项目的「路径与资产配置」中设置一个有效的本地「项目根目录」。")
        folder = roots[0] / "YOLO_image"
        if folder.is_symlink():
            raise ValueError("YOLO_image 不能是符号链接。")
        try:
            folder.mkdir(exist_ok=True)
        except FileExistsError as exc:
            raise ValueError(f"无法创建图片目录，已有同名文件：{folder}") from exc
        except PermissionError as exc:
            raise ValueError(f"没有权限创建图片目录：{folder}") from exc
        path = folder / f"{key}.{suffix}"
        stream = path.open("xb")
        try:
            with stream:
                stream.write(body)
            db.execute("INSERT INTO project_images VALUES(?,?,?)", (key, project, str(path)))
            db.commit()
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return {"id": key, "folder": str(folder)}


def locate(workspace, project, key):
    with workspace.connection() as db:
        row = db.execute("SELECT path FROM project_images WHERE project=? AND id=?", (project, key)).fetchone()
    if not row:
        raise ValueError("未找到项目图片。")
    path = Path(row["path"])
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("图片文件已移动或清理。")
    return path
