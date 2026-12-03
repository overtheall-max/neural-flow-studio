# 本项目 Graphify

一份用户级官方 CLI/skill，各项目独立配置与 graphify-out。公共配置块随 config-sync 更新；项目额外排除项写在 `.graphifyignore` 管理块外，语言映射等写在 `.graphifyrc` 管理块外。

在本项目根目录建立或更新代码图：

```bash
python3 ~/.gemini/config/plugins/project-workflow-suite/skills/project-workflow/scripts/projectctl.py graph-build --project-root .
graphify query "函数名、模块名或要追踪的关系" --budget 1500
graphify explain "符号名"
```

没有共享工作流安装时，可携带项目后使用官方 CLI：

```bash
GRAPHIFY_BACKEND=none graphify extract . --code-only --max-workers 2
```

graph-build 固定只提取本地代码并禁用 LLM 后端。不会自动转写媒体、分析论文、合并其他项目、启动监听或上传云端。现有图谱可优先用于结构问题，再核对源码；代码改变后更新图谱。找不到符号或不支持某语言时直接查源文件，不把缺失节点当作没有该功能。图谱不能替代 AGENTS、CURRENT、业务授权或真实验收。

文档/课程语义图在实际任务需要时单独确定范围、模型及输出位置；不自动扫描整个媒体库。视频项目默认只索引共用工具，作品以后按主题建图。SCAD、KiCad 等格式的语义覆盖以实际提取结果为准，首批代码图不声称理解完整几何或电路。

安装或升级使用官方 graphifyy 包（Python 3.10+，推荐独立环境）；本机安装在 `~/.local/share/project-tools/graphify`，命令在 `~/.local/bin/graphify`。Antigravity skill 来自同版本包内 skill.md 与 skills/claude/references（官方 antigravity 目标所用文件），装在全局插件 project-workflow-suite；仅安装这部分，不运行会附加 hooks 的整套 always-on 安装。升级后同步匹配的官方 skill，保留本项目边界。

当前官方 graph.html 使用公开 CDN 的 vis-network 9.1.6 脚本，首次打开可视化需要网络；代码提取、JSON 图谱和 CLI 查询不依赖该 CDN，也不依赖 Graphify 官网服务。
