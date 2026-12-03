# 后端操作逻辑审查（2026-10-30）

本次只审查，没有修改生产代码、现有测试或用户项目。复现使用 `/private/tmp/nfs-backend-audit-*` 的独立 home、生成的 NPZ 和 PNG，调用真实 FastAPI 与独立 worker。下述状态为 **confirmed**，没有把代码猜测列为已发生缺陷。严重程度：P1 优先修复核心结果错误/常用流程失败；P2 普通功能边界或反馈不合理。

完整机器证据：[backend-reproductions.json](backend-reproductions.json)。可重复脚本：[基础检查](backend_probe.py)、[封装/备份边界](backend_probe_boundaries.py)、[标签同因范围](backend_probe_labels.py)。从项目根以 `.build-venv/bin/python docs/逻辑审查-20261030/backend_probe.py` 开始，再依次运行后两项；脚本只创建临时项目。首个脚本会重新生成本报告目录的 JSON 证据，后两项追加自己的检查。

## B1 · P1 · 输出适配丢失类别映射，导致正确预测被统计为全错

- **触发：**导入标签为 `[10,20]` 或 `cat/dog` 的普通分类数据；使用内置网络训练；在分类输出选择 Softmax。同一已保存模型切换 identity/softmax/argmax 可复现，不需要异常输入。
- **实际：**数字标签训练最后轮网络 accuracy 为 **1.0**；Softmax 输出 32 条 prediction 变成 0/1，truth 仍是 10/20，因此 correct_count=0、incorrect_count=32。字符串标签同一模型运行，identity 为 **32/32 正确**，softmax 与 argmax 均为 **0/32 正确**。再将 Softmax 适配接到声明 cat/dog 的真实 route，图校验通过，worker 报“预测类别未列入分发配置”。
- **预期：**对原分类结果做分数表达应保留真实类别映射。argmax 的“位置索引”确实是界面明示选项，但若保留索引表达，就不能继续拿索引与原始类别标签直接计算分类对错；应映射回原类别或明确该结果不是可比较的类别判断。
- **原因/位置：**[engine.py:510](../../backend/neural_studio/engine.py#L510) 先正确把模型索引映射到真实类；[engine.py:663](../../backend/neural_studio/engine.py#L663) 和 [engine.py:665](../../backend/neural_studio/engine.py#L665) 在适配时直接用 argmax 索引覆盖 `predictions`；[engine.py:487](../../backend/neural_studio/engine.py#L487) 的对错比较仍使用原 truth。`Batch` 没有携带完整类别索引映射。
- **证据条目：**`softmax_output_loses_nonzero_class_labels`、`string_labels_adapter_and_route`，含各次真实 run_id、结果摘要和样本行。这是错误比较和路由的同一原因，不拆为多个缺陷计数。

## B2 · P1 · 将真实数字图片文件夹接入数字模板会因标签类型不同而失败

- **触发：**新建手写数字项目；导入按 `0/`、`1/` 等子文件夹分类的 PNG 图片，图片尺寸选 8×8；把训练输入换成该数据，清空可选验证/测试绑定；直接训练。复现使用 0/1 两个文件夹、每类 4 张生成图片。
- **实际：**数据预览显示类别 `['0','1']`，默认模板分发声明为数字 `[0,1,…,9]`。校验 valid=true，worker 第一次分类分发便失败：“预测类别未列入分发配置；请补齐类别后重试”。同样显示为 0/1 的类别，实际是字符串与数字不相等。
- **预期：**导入正常命名的数字分类文件夹后，应明确、可见地适配模板类别契约，或在训练前指出标签类型与分发配置不匹配，并给出能执行的修改方式；不能让用户看见已有 0/1 仍被要求“补齐类别”。
- **原因/位置：**[data.py:202](../../backend/neural_studio/data.py#L202) 与 [data.py:203](../../backend/neural_studio/data.py#L203) 保留文件夹名称为字符串；[projects.py:198](../../backend/neural_studio/projects.py#L198) 的新模板采用 `list(range(10))`；[engine.py:603](../../backend/neural_studio/engine.py#L603) 严格按值/类型检查预测是否位于声明类别。当前预校验没有把数据标签与该路由配置对应检查。
- **证据条目：**`numeric_digit_folder_labels_do_not_match_template_routes`，包含真实导入的标签、声明类别、校验响应和失败记录。本项不同于 B1：没有使用任何输出适配。

## B3 · P2 · 17 类有效流程不能封装，且错误没有说明真正上限

- **触发：**建立一个正常网络→per_class 路由→17 个独立出口的图，保存；点击不包含权重的封装。
- **实际：**图本身 valid=true，17 个出口在节点/边上限内；封装返回 HTTP 422，“模块外部端口名称无效或输出端口重复”。实际端口 `out_1…out_17` 唯一且格式合法，失败原因是共用的代码模块端口校验只允许 16 个。
- **预期：**流程配置与封装能力的边界应一致，或在建立/导出前明确说明 16 个外部接口的限制。当前提示错误地让用户排查名称或重复，无法知道应减少出口数量。
- **原因/位置：**[classification.py:14](../../backend/neural_studio/classification.py#L14) 和 graph 支持 1～64 类；[registry.py:202](../../backend/neural_studio/registry.py#L202) 对封装项目也调用 `port_names`；[custom_modules.py:26](../../backend/neural_studio/custom_modules.py#L26) 限制最多 16 个，随后 registry 将原因替换成名称错误。
- **证据条目：**`valid_seventeen_class_graph_cannot_be_published`。这既是已确认的能力边界冲突，也是已确认的误导性错误反馈；不声称当前承诺了无限接口。

## B4 · P2 · 外部输出的备份导入保留了不可打开的历史结果

- **触发：**分类出口选择临时外部绝对目录，真实运行；导出 `.nfproject`；在新项目 ID 下导入；进入该次历史分类结果。
- **实际：**导出与导入都成功，原历史结果为 2/2 正确；导入后旧 run 仍被保留，但查询分类结果返回 HTTP 422“此文件不是当前项目已登记的输出”。新运行正常完成，输出已改为项目内 `outputs`。旧 run 的 result 仍引用旧项目外部命名空间，备份未携带该输出文件；即使原文件仍在本机，也不能被新项目读取。
- **预期：**外部输出不随备份迁移是已有文档边界，本审查不把它误报为偷偷删除数据。操作层面应明确标记这些历史结果不可用，或由用户选择一并打包/迁移；不能把保留的完成历史呈现为可正常查看，点击后才返回路径归属错误。
- **原因/位置：**[registry.py:479](../../backend/neural_studio/registry.py#L479) 只归档项目目录；[projects.py:475](../../backend/neural_studio/projects.py#L475) 重置当前图绝对目录，但导入历史只修改 project_id；[classification.py:98](../../backend/neural_studio/classification.py#L98) 直接读取旧绝对结果路径，[runs.py:553](../../backend/neural_studio/runs.py#L553) 正确拒绝跨项目命名空间。这一拒绝本身不应放宽，问题是备份可用性状态和 UI 反馈没有匹配。
- **证据条目：**`external_output_backup_has_unreadable_history`、`import_isolation_and_future_run`。

## 与生命周期审查重叠的确认项

本审查还独立复现了两项，主控已交另一审查 Agent 统一负责，**不重复计入上面四项**：

- 已生成 160 条输出后取消，engine 保存 partial result.json，但 API 的 result 为 null，分类结果显示 count=0。对照 [lifecycle-evidence.json](lifecycle-evidence.json)。生产位置为 runs.py 的 cancelled 终态分支跳过结果加载，以及 classification.py 只读 meta.result.outputs。
- batch_size=2048 经设置/预校验接受，启动 HTTP 201，worker 随后因自身上限 1024 失败。对照同一生命周期证据，勿重复列 bug。

## 覆盖与未覆盖

| 范围 | 本次方式与结果 |
|---|---|
| 多输入来源、训练/验证隔离 | 实际 API 尝试在 combined 的单个来源复用训练/验证绑定，正确拒绝；未将此候选当 bug。源码核对 ID 严格配对、按位置的显式选择、标签冲突拦截。 |
| 普通分类保存与复用 | cat/dog 网络真实训练保存，三个适配变体复用同一模型；identity 32/32 正确。无标签/空类别/错分分页的前一轮专属 4 项证据仍有效，本次未把重复测试算新覆盖。 |
| 训练控制与结果保留 | 实际等到样本落盘再取消；发现结果索引丢失，与生命周期审查合并。 |
| 分类统计/路由 | 数字非零标签、字符串标签、identity/softmax/argmax、适配后 route、真实文件夹数字标签；发现 B1/B2。 |
| 封装边界 | 真实保存 17 类合法图并调用封装 API，发现 B3；源码核对接口映射、状态签名、源路径剥离与导入代码重新信任。未执行未经用户信任的外部代码。 |
| 项目导出/导入 | 真实外部输出→备份→新 ID 导入→历史查询→新运行；发现 B4，新运行成功。跨项目读取另一运行返回 404，隔离正常。 |
| 输出/中间目录安全 | 源码检查项目专属外部命名空间与相对路径保护；本次未进行符号链接竞态或破坏性测试，不将未测猜想列为缺陷。 |
| 不在本次后端实证中 | 正式 App 原生菜单、MPS 本轮复跑、海量数据分页性能、第三方任意代码行为；真实 UI 由主控负责。没有声称覆盖所有可能组合。 |

本文件没有 suspected 缺陷条目。尚未实际触发的猜想均未列入问题清单。
