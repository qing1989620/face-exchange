# Face Exchange · 本地实时换脸

Windows 单人摄像头演示。应用启动后打开摄像头，检测到正脸时自动换脸。默认使用内置虚构人像和 CPU，也可以切换到自己的本地人像。首次安装需要联网，运行时摄像头画面和人脸特征都在本机处理。

## 一键部署

**适用系统**　Windows 10/11 x64。首次运行前连接网络。要实测实时画面，请接上摄像头并允许 Windows 桌面应用访问它。

1. 用 Git 拉取项目，或在 GitHub 点击 **Code → Download ZIP** 后解压整个目录。

   ```powershell
   git clone https://github.com/qing1989620/face-exchange.git
   cd face-exchange
   ```

2. 双击 **`Deploy.cmd`**。脚本会查找 64 位 Python 3.12。如果本机没有 Python 3.12 且有 WinGet，脚本会为当前 Windows 用户安装 Python。随后在项目内创建 `.venv`，安装依赖，从 Google 下载 MediaPipe 模型并校验 SHA-256，最后打开预览。
3. 面向摄像头，画面右侧可选择人像、摄像头编号和分辨率。默认分辨率为 `640 × 480`。如果眼前没有摄像头，按 **R** 仍可用内置样片彩排。

安装成功后，**再次双击 `Deploy.cmd` 可离线启动**。如果你移动了项目目录，建议把项目连同模型一起移过去，并在新位置重建 `.venv`。只想检查安装时，可以在 PowerShell 运行：

```powershell
.\Deploy.cmd -CheckOnly
```

这会运行单帧人脸追踪、换脸和备用视频解码检查，并在控制台返回结果。

## 现场操作

| 按键 | 功能 |
| --- | --- |
| `C` | 开启摄像头，或按所选编号和分辨率重新连接 |
| `Space` | 在自动换脸和原画之间切换 |
| `R` | 用内置虚构人像样片彩排 |
| `F11` | 进入或退出全屏 |
| `B` | 播放 12 秒备用片，也可从 PPT 播放 `assets/backup.mp4` |
| `Esc` | 全屏时退出全屏，窗口模式下停止采集 |

有扩展屏时，先把窗口移到投影屏上，再按 `F11`。状态栏的 `FPS` 是处理线程输出画面的节奏，`处理 ms` 是单帧追踪和合成时间。摄像头的实际送帧速度会限制现场帧率。[一页技术调研](docs/technical-brief.pdf)

## 添加自己的换脸素材

临时使用时，在程序里点 **选择已授权照片**，选一张正面单人照。想让照片出现在人像下拉框中，可以按下面的结构放置照片。再次打开下拉框时，列表会自动刷新。

```text
portraits/
  讲师授权素材/
    01-reference.jpg
    02-reference.png
```

文件夹名会出现在人像下拉框里。每个文件夹只放一个人的照片。几何换脸使用按文件名排序的第一张，CUDA 模式也会利用同目录的其他清晰脸部照片。**想逐张比较效果时，每张照片单独建一个文件夹**，例如 `讲师-01正脸` 和 `讲师-02微侧`。保持摄像头位置和光线一致，再用下拉框切换。CUDA 初始化完成后，窗口左上会恢复显示「CUDA 神经换脸」。还可以在启动时指定人像：

```powershell
.\Deploy.cmd -Profile '讲师授权素材'
```

内置预览使用虚构人物。自定义照片目录由 Git 忽略，公开展示真人合成画面前请确认照片和肖像用途已获授权。换脸画面带有可见的合成标识。

## 可选 CUDA 神经换脸

默认部署已包含完整的 CPU 演示。要启用神经换脸，请先成功完成一次一键部署，再按以下步骤配置 NVIDIA 环境。

1. 准备兼容的 NVIDIA 驱动、CUDA 12.x 和 cuDNN 9.x 运行时。可按 ONNX Runtime 文档配置系统 DLL。程序也会识别基础 Python 3.12 环境中 CUDA 版 PyTorch 提供的 DLL。[CUDA Execution Provider 官方说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
2. 在项目目录为 `.venv` 安装可选依赖。

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
   ```

3. 将你有权使用的 `inswapper_128_fp16.onnx` 和 `arcface_w600k_r50.onnx` 放进 `models/`。示例所用公开预训练权重适用于非商业研究，具体用途以权重许可为准。[InsightFace 权重说明](https://github.com/deepinsight/insightface) · [FaceFusion 模型许可](https://docs.facefusion.io/introduction/licenses)
4. 重启 `Deploy.cmd`。初始化期间先用 CPU。界面左上显示 **CUDA 神经换脸** 即代表 NVIDIA 推理已启用。CUDA 不可用时，应用保留 CPU 换脸。

## 常见问题

| 情况 | 处理方法 |
| --- | --- |
| 系统找不到 Python 或 WinGet | 从 [Python 官网](https://www.python.org/downloads/windows/) 安装 Python 3.12 x64，保留 Tcl/Tk，然后重新双击 `Deploy.cmd`。 |
| 依赖或模型下载失败 | 检查网络后重新运行。也可将 [Google 官方模型文件](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) 手动放到 `assets/face_landmarker.task`，脚本会校验文件。 |
| 缺少 `VCRUNTIME` 或 OpenCV 无法加载 | 安装 [Microsoft Visual C++ x64 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/)，然后重新运行。 |
| 摄像头打不开 | 关闭占用摄像头的视频软件。在 Windows 的 **隐私和安全性 → 摄像头** 中允许桌面应用访问摄像头。切换编号后按 `C` 重连。 |
| 帧率低或效果抖动 | 先使用 `640 × 480`，给脸部正面补光，并保持下巴和额头完整入镜。 |

## 开发者入口

- `live.py` 是一键部署使用的自动摄像头入口。`app.py` 是带手动启动的讲座控制台。
- 可用 `.\.venv\Scripts\python.exe prepare_demo.py benchmark` 测试 CPU 换脸。重新渲染备用片时，先安装 `imageio-ffmpeg==0.6.0`，再运行 `prepare_demo.py render`。
- 要生成便携包，先运行 `Deploy.cmd -CheckOnly` 准备依赖和模型，再安装 `pyinstaller==6.19.0` 并运行 `package_demo.ps1`。
- 内置素材和模型来源见 [素材与许可](assets/素材与许可.txt)。摄像头帧、个人肖像、可选换脸权重和本地产物均不随项目分发。
