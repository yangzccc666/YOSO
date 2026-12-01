# YOLO项目平台 v26.1.10

- 修复 Windows ONNX 导出日志乱码和日志读取异常后持续等待的问题。
- 为 ONNX 导出增加计算图校验、最终文件保存及等待进度提示，完善 Windows 终止处理。
- 视频抽帧输出支持中文转无声调拼音，连接符统一为英文下划线。
- 项目长文本支持上传或粘贴图片，统一保存到项目根目录下自动创建的 YOLO_image 文件夹。
- 减少正常 API 查询日志，降低后台任务及构建队列空闲时的查询频率。
- YOLO 训练增加 fliplr、flipud、degrees、shear、perspective、mosaic 配置，并实际传入训练命令。

## 训练参数说明

新增加的参数会显式传给 Ultralytics。平台默认值为 fliplr=0、flipud=0、degrees=3、shear=0、perspective=0、mosaic=0。
旧版没有传入这六项时，实际值由训练环境决定。请按历史训练目录的 args.yaml 核对并设置，以复现之前的训练效果。

## 下载与运行

Windows x64、Linux x64、macOS Intel 和 Apple Silicon 均提供独立下载包。
PT 推理及 ONNX 导出使用本机配置的 YOLO Python 环境，环境安装脚本单独提供。
如导出提示缺少 onnx，请在所选环境执行 python -m pip install "onnx>=1.16,<2"。
