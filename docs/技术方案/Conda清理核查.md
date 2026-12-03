# Conda 最小保留集合核查

检查日期：2026-10-29。执行者：Conda 核查子智能体。只读检查；未删除环境、安装包或修改系统配置。本文件提供给主智能体执行，不表示清理已完成。

## 结论

建议保留 **一个现有 Conda 环境：`/opt/anaconda3` base**。删除其 4 个命名子环境，并移除 `/opt/miniconda3` 的 5 个命名子环境和该重复管理器。无需为本次桌面应用另建一个长期 Conda 环境。

保留 base 的依据是归档 Codex 项目的明确运行入口与当前可用依赖；删除建议同时结合项目引用、真实配置、解释器链接、运行进程、包清单归属与用户最新范围，不仅依赖字符串搜索的空结果。

用户最新范围为“Conda 环境，除了 Codex 项目要用到的剩下的全清理，能替代的全替代，尽量少，其他环节先不动，然后部署”。因此不以保留非 Codex 项目的 YOLO 工作流为前置条件，也不为已无 Codex 消费方的工具向 base 补装大量替代包。

## 精确清理集合

| 路径 | 结论 | 已核实内容 |
|---|---|---|
| `/opt/anaconda3` | 保留 | 26年电赛运行与测试文档直接引用；含现有 PyTorch、NumPy、OpenCV、Ultralytics，可用于本次构建 |
| `/opt/anaconda3/envs/video` | 可清理 | MoviePy/OpenCV/ONNX；Codex 视频工具使用工作台独立环境，未发现配置、链接或进程依赖此目录 |
| `/opt/anaconda3/envs/pdfmd` | 可清理 | Marker PDF/Surya；未发现 Codex 项目消费者；未发现转换成果混放在环境内 |
| `/opt/anaconda3/envs/tslt` | 可清理 | requests 等网络包；未发现 Codex 项目消费者或独立业务文件 |
| `/opt/anaconda3/envs/pandoc` | 可清理 | 只有基础 Python 包，环境内没有 pandoc 程序；既有 Homebrew Pandoc 与该环境无关 |
| `/opt/miniconda3/envs/yolo` | 可清理 | 只有基础 Python 包；无 Codex 引用、软链接或运行进程 |
| `/opt/miniconda3/envs/yolov13` | 可清理 | 只有基础 Python 包；非 Codex 的 PycharmProjects/yolov13 README 使用此名称，属于用户此次允许放弃的 Conda 使用范围 |
| `/opt/miniconda3/envs/yolov13-py311` | 可清理 | PyTorch 2.9/YOLO；未发现 Codex 项目使用，未宣称与另一个 YOLO 环境行为完全相同 |
| `/opt/miniconda3/envs/py311yolov13` | 可清理 | PyTorch 2.2/YOLO；未发现 Codex 项目使用，未执行其训练或硬件动作 |
| `/opt/miniconda3/envs/？？？` | 可清理 | 只有基础 Python 包；无 Codex 引用或业务文件 |
| `/opt/miniconda3` | 子环境处理后可移除 | 第二套管理器；shell 初始化指向 Anaconda；未发现外部可执行软链接、venv 基础解释器或运行进程依赖 |

`/opt/miniconda3` 整体约 3.45 GiB，4 个 Anaconda 子环境逐目录统计约 1.96 GiB。共享硬链接及 APFS 共享块使这些数值不能直接当作最终释放空间。移除重复管理器会同时移除其内部包缓存；不清理保留的 `/opt/anaconda3/pkgs`，也不触碰用户的 pip/npm/Homebrew/模型缓存。

## Codex 项目依赖核实

- `archived-projects/26年电赛/steelball_h_control/README.md:467` 以及两个保留变体的 README 明确使用 `/opt/anaconda3/bin/python3.13`；源码包含 NumPy、OpenCV 等导入。base 中 `numpy 2.1.3`、`cv2 4.11.0`、`ultralytics 8.3.226`、`torch 2.10.0.dev20251105` 实际导入成功。
- base 的 `serial` 当前缺失，这是清理前已存在的状态；未声称归档电赛的全部硬件功能已重新验收，也不因本次清理擅自启动串口/硬件或安装 TensorRT。保留 base 不降低其当前能力。
- `active-projects/夜之主的工作台/.project/CURRENT.txt` 明确登记 7 个项目虚拟环境；`~/Library/Application Support/LocalMediaGrabber/settings.json` 实际 `audio_python` 与 `asr_python` 分别指向工作台 `runtime/audio/.venv/bin/python` 与 `runtime/asr-evaluation/.venv/bin/python`。
- `active-projects/视频总结/docs/工具/共用/resources.py` 读取上述工作台设置，使用同一独立 venv；默认路径也不指向 Conda 子环境。
- OpenSCAD 查看器的实际 package.json 使用 Node；辉光管时钟的源码及配置未发现这些 Conda 前缀引用。
- ROS 的 Conda/Micromamba 引用是远端 G15/Linux 的 `~/ros-environments/mamba/envs/...`，不是本机两个 `/opt` 目录；本轮不改远端环境。
- 项目树、Documents/Codex、Documents/ChatGPT、LaunchAgents 的可执行脚本与配置检索，以及项目软链接和 pyvenv.cfg 检查，未发现保留的 venv 基于候选删除环境。
- `.zprofile`、`.zshrc`、`.bash_profile` 未引用候选删除前缀；shell Conda 初始化使用 `/opt/anaconda3`。`/usr/local/bin`、`/opt/homebrew/bin` 和用户 Applications 的直接软链接未指向候选删除目录。

## 环境中是否混有用户原件

对 Conda `conda-meta/*.json` 的 `files/paths_data` 与 pip `*.dist-info/RECORD` 建立包文件清单，再检查环境内所有非 `__pycache__` 文件；Miniconda base 排除另行检查的 envs 和其下载缓存目录。

| 环境 | 检查文件数 | 包清单之外的条目 |
|---|---:|---|
| video | 18,594 | 环境管理器的 `etc/aau_token` |
| pdfmd | 31,294 | 同上；`site-packages/static/fonts/GoNotoCurrent-Regular.ttf` |
| tslt | 6,886 | `etc/aau_token` |
| pandoc | 6,682 | `etc/aau_token` |
| Miniconda base | 13,841 | `.condarc` 和 Python.app 的标准包装文件 |
| yolov13-py311 | 43,386 | `etc/aau_token` |
| yolo | 6,643 | `etc/aau_token` |
| py311yolov13 | 36,063 | `etc/aau_token` |
| yolov13 | 6,682 | `etc/aau_token` |
| ？？？ | 6,643 | `etc/aau_token` |

未读取 token 内容。pdfmd 的字体由已安装 Marker/Surya settings 明确作为包内字体资源使用；未发现用户 PDF、导出 Markdown、训练权重或数据集等混放成果。目录内没有指向外部非系统资源的符号链接。

## 运行进程与执行建议

本次沙箱外只读 `ps` 可执行路径与 Python 进程打开文件检查，未发现候选删除环境的活动进程或被加载的库。进程状态是瞬时证据，实际删除前宜再检查一次；不要杀宽范围 Python 进程。

先处理精确命名环境，再移除重复的 Miniconda 管理器，最后仅清理 `~/.conda/environments.txt` 中对应失效条目。不得删除 Anaconda 根目录、修改工作台 venv、删除 PycharmProjects/yolov13 源码、改变 shell 其他配置或清空模型缓存。若 Conda 移除工具遗留已经核实的环境资源，主智能体可在同一精确路径内完成收尾。

本次没有声称 Marker、两个 YOLO 环境和全部其他工具都能由 Anaconda base 等价替代；它们没有当前 Codex 消费方，按用户范围取消保留即可。现有独立 venv 的共享方式继续沿用，避免为“合并”改动用户本次明确暂不处理的其他环境。
