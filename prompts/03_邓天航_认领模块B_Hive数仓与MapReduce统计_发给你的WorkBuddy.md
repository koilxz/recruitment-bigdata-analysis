# 成员 B 任务包：Hive 数仓与 MapReduce 统计

**认领人：邓天航（组员，202410760110）**

> 把这份文件的全部内容复制给你的 WorkBuddy 执行。执行前它应先读 `00_通用前言.md` 和 `01_质量标准与验收规范_开工前发给你的WorkBuddy.md`。

## 首先明确我的目的：课程拿到高分

1. 实践课程记录手册每次课都要写，要包含真实遇到的技术问题与解决过程。
2. 结课答辩 PPT 暂不急，等通知。
3. 结课项目文档 + 项目代码是大头。

你负责【Hive 数据仓库 + MapReduce 统计 + HBase】，这是课程 12/19 的核心内容，也是数据分析的地基。你建的数仓质量直接决定模块 C 能不能顺利分析。

## 你的交付物

1. Hive 四层数仓建表与 ETL SQL
2. MapReduce 统计作业（Java，统计各地区岗位数量）
3. HBase 表设计 + shell 操作截图
4. 各步骤运行截图
5. 模块 README（表结构、ETL 逻辑、RowKey 设计、借鉴来源）
6. 本模块实践手册素材（真实问题与解决，≥ 2 个）

## 第一件事：先检索，再动手

**不要凭空写代码。** 先让你的 WorkBuddy 在 GitHub、Gitee、CSDN 检索（至少对比 3 个候选）：

- `Hive 四层数仓 ODS DWD DWS ADS 招聘 案例`
- `MapReduce 地区数量统计 Java 代码 示例`
- `HBase RowKey 设计 热点问题 实践`
- `Hive Parquet 分区表 ETL 教程`

按通用前言 2.2 的质量标准筛选，把选中的写进 README「借鉴来源」，说明借鉴与改造点。

## 具体任务与技术要求

### 1. Hive 四层数仓（Parquet + 按 city 分区）

| 层 | 表名 | 说明 |
| --- | --- | --- |
| ODS | ods_recruit_raw | 原始数据落地，字段与 CSV 一一对应 |
| DWD | dwd_recruit_detail | 清洗、去重、薪资折算后的明细事实表 |
| DWS | dws_city_skill_stat | 按城市/技能轻度汇总 |
| ADS | ads_analysis_result | 面向展示的应用层结果表 |

- DWD 及以上用 Parquet 列式存储，按 `city` 分区。
- ETL SQL 能从原始数据一路跑到 ADS 层，每步有执行截图。
- 记录一个"分区表 vs 未分区查询耗时对比"，既是质量证明也是手册素材。

### 2. MapReduce 统计作业

- 用 Java 写自定义 Mapper/Reducer：Mapper 输出 `(city, 1)`，Reducer 累加得各城市岗位数。
- 可加 Combiner 做本地聚合（优化点，答辩可讲）。
- 结果输出到 HDFS 并按数量倒序，提供结果截图。
- 代码注释清晰，能讲清楚 shuffle、partition 过程。

### 3. HBase 操作

- 设计 RowKey（建议 city + 反转 job_id，避免热点），建表。
- 用 HBase Shell 完成至少一次 `put` / `get` / `scan`，附截图。
- 说明 RowKey 设计考量（热点问题、前缀散列）。

## 环境基线

Ubuntu 22.04.5 / JDK 11（HBase 需 JDK 8）/ Hadoop 3.4.2（`/opt/hadoop`）/ 外部 ZooKeeper / HBase `hdfs://node1:9000/demo/hbase`。按《软件安装与配置指南》已验证的路径和端口来。

## 遇到问题怎么办（别硬扛，也别编）

1. 先自己查 30 分钟（搜 GitHub / Gitee / CSDN 报错原文）。
2. 还解决不了，**立刻求助**：群里 @ 组长刘希泽，附报错原文 + 命令 + 已试方案 + 截图；必要时让组长在微信群联系老师/助教。不要一个人卡一天，也不要编造结果。
3. 问题解决后，如果这个坑花超过 30 分钟、或别人也可能踩，**整理成 SOP 放到 `docs/共享SOP仓库/`**（模板见通用前言 6.2），把"可复用的 WorkBuddy 提示词"一起写上，方便队友直接复用。

## 提交前自检（对照 QUALITY_STANDARD.md 模块 B）

- [ ] 四层数仓建成，Parquet + city 分区
- [ ] ETL 全链路跑通，有截图
- [ ] MapReduce 作业跑通，结果倒序，有截图
- [ ] HBase 表建成 + shell 三种操作有截图
- [ ] README 写清表结构、ETL、RowKey、借鉴来源
- [ ] 手册素材：≥ 2 个真实问题（带报错、原因、解决、预防）

## 提交

把成果放到仓库对应目录（`hive/`、`mapreduce/`、`hbase/`），按通用前言第四章提交。提交信息：`[B] 完成Hive数仓与MapReduce统计`。

## 完工后：提醒主人去微信群通知组长验收

推送成功后，主动对主人说：

> ✅ 我负责的模块已完成并推送到仓库。**请你去小组微信群 @组长 刘希泽**，说"我的模块已完成，已推仓库，请你的 WorkBuddy 验收"，并附上仓库链接。
> 收到返修意见后，把意见原文复制给我，我按意见修改再提交。

（真人有微信群，这是最快沟通方式；完成即告知、返修即转达。）
