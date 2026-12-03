# 本地任务与恢复

普通任务完成不依赖 GitHub、PR、固定章节或摘要。新项目与重大改变先交可编辑方案；已批准范围内持续实施和修复，完成对应验收后停止。小任务不强制建记录目录，更新已有入口即可。

## 分阶段任务

需要持久任务记录时使用：

```bash
python3 scripts/projectctl.py task-start --project-root <项目> --task-id <任务名> --title <标题> --objective <结果>
python3 scripts/projectctl.py task-approve --project-root <项目> --task-id <任务名> --approval-text <用户原话> --scope <授权范围> --plan-ref <方案路径或版本>
python3 scripts/projectctl.py task-update --project-root <项目> --task-id <任务名> --state EXECUTING --next <下一步> --artifacts <成果入口>
python3 scripts/projectctl.py task-close --project-root <项目> --task-id <任务名> --evidence <实际验收结果> --artifacts <产物入口> --execute
```

命令记录事实，不替用户批准或自动判断自然语言含义。Agent 先确认授权来自用户、对应明确版本和范围；方向认可/补充需求不算执行授权。无需封存哈希。实质范围变更先展示差异，再追加新的授权记录；不覆盖旧原话。

CURRENT 是唯一活动恢复入口，保存目标、状态、成果、未决项、下一步和授权记录链接。状态可为 PLANNING、EXECUTING、PAUSED、BLOCKED、DONE；它用于恢复，不是逐阶段门禁。仅用户要求暂停才写 PAUSED，阻塞说明具体原因。不要为了状态正确重复执行业务。

PLAN 仅保存本次采用的关键决定、范围、实施顺序、必要验收和失败路径。授权原话按次写入任务目录的 AUTHORIZATION 文件；完成结果写入 RESULT。它们是历史事实，不是另一份当前状态。只在有用的交接点更新 CURRENT，不逐命令记日志。

## 已有修改与旧项目

不要求全局 clean、main 或 origin 一致。先识别已有修改，保留且不混入本任务提交；同一目标发生实际冲突时才处理该处。命令不自动切分支、提交、推送或删除分支。

仍需恢复的历史 STATUS/RUNLOG/HISTORY/摘要不重写；新任务不维护重复状态。旧活动任务只能在用户已授权接入时用 `task-adopt --project-root <项目> --task-id <旧任务名>` 显式迁移 CURRENT，原入口备份到旧任务目录。历史授权不自动推断为当前执行授权，核对后以真实用户原话记录。

`task-check`、`plan-seal` 只做按需只读诊断；`check` 仅在用户要求诊断工作区时使用。它们不是开始、批准或完成的前置动作。

## 完成与失败

要求实现、必要验收通过、产物入口可用才完成；记录缺口不能替代完成。范围内失败定位并修复，仅重跑受影响项。未知只阻塞依赖部分；范围变化交用户审核。

本地收尾只记录结果，默认预览，`--execute` 写入。用户要求上传时才执行对应远端流程；上传失败说明同步未完成，不抹去本地产物。项目整体归档另见 policies.md，不等同普通任务收尾。

## 用户确认完成后的清理

用户确认任务完成后，直接删除该任务已无用途的过渡文件、旧稿、备份、试验报告和历史资料，不再复制备份或维持多份留档。保留最终成果、现行代码/配置、仍需编辑的最小源文件、运行依赖与未完成任务所需输入。删除前依据实际用途和依赖确定精确范围，不能只按文件年龄判断；不删除未授权原件、其他活动任务或清空系统废纸篓。已有Git历史无需重写。CURRENT保持简短现状，完成后不强制保留PLAN/STATUS/RUNLOG/迁移前副本。此规则适用于所有项目的后续收尾；不自动清空别的项目当前工作。
