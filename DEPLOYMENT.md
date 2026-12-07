# Neural Flow Studio 本机部署与使用

本机日常入口是 **`/Applications/Neural Flow Studio.app`**。在 Finder 的“应用程序”中双击打开，也可拖到 Dock。App 自动启动自己的本地服务并显示独立窗口；日常使用无需打开终端、激活 Python 环境、启动 Vite 或输入网址。

本页对应 **0.3.4，macOS arm64**。安装包为 `release/Neural-Flow-Studio-0.3.4-arm64.dmg`。正式 App 已直接更新并启动；旧分类项目已自动准备并保存通用分类出口，原有模型和历史文件校验未变，XV 主题跨重启保留。分类输出修复与测试见 [0.3.4交付报告](docs/分类输出-20261030/交付报告.md)，三套主题设计见 [0.3.3交付报告](docs/主题-20261030/交付报告.md)。

已有项目保存在独立数据目录，升级时保留原项目。“手写数字演示（已训练）”属于此前保留的演示；旧项目的类别输出和输出转换会在工作副本中自动准备，保存后使用；兼容的训练模型可继续复用。

## 日常操作

1. 打开 App，从首页新建项目或打开已有项目。分类出口根据实际类别生成；自动类别或手动类别在“类别分流”模块的齿轮设置中管理。
2. 单击模块选中它，点击模块齿轮编辑数据、参数或目录；配置以弹窗按需打开。空白项目先绑定所需输入数据，再连接并保存。
3. 在训练设置中选择设备与是否保存模型。“训练回放”默认关闭，关闭时跳过训练阶段的逐样本运动以保持训练速度，验证、测试和运行模式的逐样本观察照常保留；若需要同时观察训练轮次的逐样本运动，在开始前开启。
4. “保存记录”独立控制已生成事件是否持久保存。关闭训练回放仍会保留验证/测试轨迹、训练指标、模型保存功能及分类结果；仅开启保存记录不会补出训练阶段轨迹。
5. 训练或运行后，点击输出卡底部“查看结果”，查看原图、预测、真实标签和对错，可筛选错分、阶段与轮次。进入“数字 0”出口表示模型预测为 0，不意味着真实标签一定是 0；没有真实标签时不评价对错。统计只对应当前出口、阶段和轮次。
6. 项目、模块和 Python 代码可导出；桌面使用 macOS 保存对话框选择位置。用菜单退出、`⌘Q` 或关闭窗口退出；活动任务退出需确认，退出流程保存画布并回收本 App 的服务与训练进程。

“文件”菜单提供“打开项目数据目录”“查看日志”和“重新启动本地服务”。服务异常时，可从 App 的恢复页面重试或查看日志；重新启动服务会取消当前活动任务，已保存的项目仍保留。

## 选择主题

通过原生菜单“显示 → 主题”，或项目“设置 → 外观 → 应用主题”切换：原版「神经网络工作台」、VIII「午夜矩阵」、XV「普洛斯佩罗秘仪」。首次默认原版，后续记住选择。布局和计算行为不变；首页、窗口标题、启动页和运行中的Dock图标跟随主题。Finder中的App名称和静态图标保持原版。

## 数据、日志与备份

| 内容 | 本机位置 |
|---|---|
| 项目、数据、运行结果和共享模块 | `/Users/burningwithmydream/Library/Application Support/Neural Flow Studio/studio` |
| 应用日志 | `/Users/burningwithmydream/Library/Logs/Neural Flow Studio/desktop.log` |
| 完整应用用户目录 | `/Users/burningwithmydream/Library/Application Support/Neural Flow Studio` |

移动或替换 `.app` 不会替换上述用户目录。数据目录中的 `projects/` 保存各项目，`modules/` 保存显式发布的共享模块。

日常迁移优先在界面导出 `.nfproject` 项目备份和 `.nfmodule` 模块文件，再在目标 App 中导入；项目导入会创建独立身份与结果目录。整库备份时，先正常退出 App，再复制完整 `studio` 目录。不要只复制模型或结果文件后假设图结构、输入数据和模块已经一起备份。

整库恢复应在 App 退出且目标 `studio` 尚无需要保留的项目时进行。如果目标已有项目，使用界面逐项导入，避免直接覆盖或手工合并内部 ID 目录。旧源码版默认使用源码目录 `.studio`，与桌面数据目录不同；迁移旧项目也优先使用导出、导入功能。

升级时先退出 App，再用新版本替换“应用程序”中的 `.app`。本机构建配置使用 ad-hoc 签名，实际新版校验见交付报告；没有 Developer ID 签名或 Apple 公证，这不等于已经完成面向其他 Mac 的公开分发验证。保留 macOS 默认安全设置。

当前加载器支持 CSV、NPZ 与 PNG/JPEG 图片目录；自定义数值算法和完整 PyTorch 模型按项目接口接入，不自动支持任意第三方模型或原始文件格式。多输入支持按样本 ID 或明确按行配对，时间窗口配对未实现。完整需求与限制见 [43 项核对](docs/原始需求核对.md)。

## 源码开发与重新构建

以下仅供修改源码或重新制作安装包使用。源码位置为：

```text
/Users/burningwithmydream/Documents/项目/active-projects/neural-flow-studio
```

本项目保留 `.build-venv` 作为构建环境，复用原有同 ABI 的 PyTorch，并在正式 App 内收集独立运行所需的副本。不要把该 venv 直接当作 App 运行时。已保留的构建环境可按以下顺序重建：

```bash
cd "/Users/burningwithmydream/Documents/项目/active-projects/neural-flow-studio"
npm ci --prefix frontend
npm ci --prefix desktop
.build-venv/bin/python scripts/prepare_build_env.py
.build-venv/bin/python scripts/build_macos.py --stage frontend
.build-venv/bin/python scripts/build_macos.py --stage backend
.build-venv/bin/python scripts/build_macos.py --stage app
.build-venv/bin/python scripts/build_macos.py --stage dmg
```

`prepare_build_env.py` 不加 `--apply` 时只检查并输出复用计划；重建前确认环境版本仍与交付清单一致。`--stage dmg` 将已生成的 App 归档为 DMG，不重新制作另一个 App。Node.js 要求为 22.12 或更高，前端与 Electron 的具体版本由各自的 `package-lock.json` 固定。完整的环境重建、版本和验收命令见 [部署交付记录](docs/部署交付.md)。

仅调试源码 Web 服务时，可以使用独立开发数据目录：

```bash
cd "/Users/burningwithmydream/Documents/项目/active-projects/neural-flow-studio"
PYTHONPATH="$PWD/backend" STUDIO_HOME="$PWD/.studio-dev" \
  .build-venv/bin/python -m uvicorn neural_studio.api:create_app \
  --factory --host 127.0.0.1 --port 8765
```

此时用浏览器打开 `http://127.0.0.1:8765`，终端中按 `Ctrl+C` 停止。它属于开发入口，数据也与正式 App 分开。保留的 `start.py`、`Start.command` 和 Windows 启动脚本是旧源码启动工具；本次 Mac 桌面交付不使用 `start.py --setup`，也不套用原 Linux 的 `constraints-tested.txt` 重装 PyTorch。
