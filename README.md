# FaceFusion 中文工作台 · Ubuntu Desktop

本项目基于 [Elsen001/faceApp-new-id-lock](https://github.com/Elsen001/faceApp-new-id-lock/tree/352c3e9e33de029a02ca42e04bc84e7459ff088a) 的公开版本。底层沿用 [FaceFusion 3.10.1](https://github.com/facefusion/facefusion/tree/816ece1dace81bb70ba670e35f5cc997dfb490a0)，保留原项目模型、许可说明和默认开启的内容过滤。原始说明见 [README.upstream.md](README.upstream.md)。本版安装、时长和缓存规则以本页为准。

## 在 Ubuntu 启动

推荐 Ubuntu 24.04 x86_64、Python 3.12。先在项目目录运行以下命令。

```bash
sudo apt update
sudo apt install -y python3.12-venv ffmpeg curl libglib2.0-0 libgomp1
bash start.sh
```

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)。默认仅监听本机，无须注册账号。首次提交会从 GitHub 下载固定版本的程序和所需模型，耗时取决于网络。媒体由本机处理。不要把未设置访问认证的界面直接暴露到公网。

其他 Ubuntu 版本如果软件源没有 Python 3.12，可安装系统组件 `ffmpeg curl libglib2.0-0 libgomp1` 并使用已有的 `uv`。脚本在找不到 `python3.12` 时会用 `uv` 创建环境。不要替换 Ubuntu 的系统 Python。

| 命令 | 适用环境 |
|---|---|
| `bash start.sh` | 自动检测可用 NVIDIA 显卡，否则使用 CPU |
| `bash start.sh cuda` | NVIDIA 显卡，需可用的驱动和 CUDA 12 运行环境兼容性 |
| `bash start.sh cpu` | 无 NVIDIA 显卡，或先在 CPU 上检查安装 |
| `bash start.sh diffusion` | NVIDIA 与可选扩散模型，额外安装 PyTorch 等大体积依赖 |
| `bash start.sh auto --prefetch` | 启动后在后台预加载默认模型 |

启动脚本为各模式分别创建虚拟环境，按 `constraints/` 中的清单安装并检查依赖。Gradio 5.50.0 要求 Pillow 低于 12，本版固定 Pillow 11.3.0。请勿在同一环境混装 `onnxruntime` 与 `onnxruntime-gpu`。扩散模型的权重和使用权限需要另行准备。升级 Gradio 时需重新核对中文控件语言模块。

## 处理长视频

1. 在「视频处理」中选择源人脸照片和原始视频，支持 MP4、MOV、M4V、MKV、WebM、AVI。视频轨上限为 7,200 秒，支持每秒 1 至 240 帧。首次建议先用短片确认效果和速度。
2. 选择每段 1、2、5 或 10 分钟。默认 5 分钟，2 小时通常分成 24 段。点击「开始处理 / 续跑」。预处理会将原片统一为恒定帧率并按帧边界切分，随后逐段运行 FaceFusion。
3. 「暂停任务」会在当前处理段结束时保存断点。若在预处理阶段暂停，下次会重新分段。意外关机或进程退出后，重新启动并选择相同文件，保持模型、分段长度和其余参数一致，再点「开始处理 / 续跑」。可以改文件名。仅关闭浏览器可能不会停止后台任务。
4. 程序逐一校验已完成片段的大小和 SHA-256。未完成、缺失或损坏的片段会重做。合并过程中断后可复用处理结果。相同输入和参数再次提交时，已有成片通过校验即可直接取回。
5. 合并时仅拼接视频流。原片第一条音轨统一转为 AAC，保留起始偏移，过短的音轨补静音。无音轨输入输出无声 MP4。校验总帧数和时长后发布成片，再清理中间视频。暂不复制字幕、章节或其他音轨。

「匹配参考脸」在每一段都读取全片第一段的首帧，适合首帧能看清目标脸的素材。分段之间不会继承上一段的跟踪与时序状态，请抽查接缝和多人镜头。变帧率视频会转为恒帧率，预处理采用 H.264、8 位 4:2:0，不保留 HDR 母版特性。

## 存储与运行

默认数据目录是 `~/.local/share/facefusion-zh`，设置过 `XDG_DATA_HOME` 时在该目录下。长视频建议使用空闲空间充足的本地 SSD。可在第一次启动前指定位置，续跑时保持该位置不变。

```bash
FACEFUSION_DATA_DIR="/mnt/ssd/facefusion-zh" bash start.sh
```

| 子目录 | 内容与清理方式 |
|---|---|
| `outputs/` | 完成的图片和视频，确认另有备份后可自行清理 |
| `jobs/` | 断点清单、未完成任务的分段及当前段临时帧。删除任务目录将丢失对应断点 |
| `uploads/` | Gradio 上传和下载缓存，关闭程序后可清理 |
| `runtime/` | FaceFusion 运行文件和模型缓存，清理后将重新下载 |
| `work/` | 图片任务和预加载的临时文件 |

实际占用包含上传缓存、全片预分段、已渲染片段、当前一段的解码帧、成片和下载缓存。建议测量一个短片后按时长估算。对 2 小时、30 帧/秒的视频，共需处理约 216,000 帧。机器实测每秒处理 5 帧时，仅推理约需 12 小时。

默认每个片段的子进程超时为 21,600 秒。可通过 `JOB_TIMEOUT_SECONDS` 调整。另可设置 `EXECUTION_THREAD_COUNT`、`PORT` 和 `MAX_VIDEO_SECONDS`。最后一项仅能降低本版的 2 小时上限。运行记录在 WebUI 中显示中文摘要，底层程序的原始诊断保留在终端。

## 检查安装和回归测试

```bash
bash start.sh cpu --check
TEST_2H=1 bash start.sh cpu --check
```

测试包含中文控件、任务隔离、进程异常退出、坏片段重算、合并失败续跑、无声片、变帧率及音轨偏移。第二条命令还会生成 64 × 48、24 帧/秒、长 2 小时的测试图案，在第 8 段模拟中断并核对 172,800 帧与音频时长。测试渲染回调复制无声片段，不下载权重，也不衡量 GPU 推理速度或人脸效果。

仅使用有明确授权的成年人素材。禁止使用未成年人影像、未经同意的私密影像，禁止冒充、欺骗或伤害他人。遵守 FaceFusion 及各模型的许可，特别注意仅限研究或非商业使用的条款。
