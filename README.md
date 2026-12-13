# 互联网招聘数据分析与岗位需求预测系统

> 三峡大学《大数据行业项目部署实践》课程项目 · 选题 08
> 目标：课程拿高分 · 完整覆盖课程技术栈 · 真实可落地

## 一、项目简介

以招聘平台岗位数据为对象，搭建从数据采集、分布式存储、数据仓库、离线统计、多维分析到机器学习预测与可视化的完整大数据流水线，输出互联网人才需求分析报告。

技术链：**HDFS → Hive → MapReduce → Spark SQL → Spark MLlib → HBase / Azkaban → 可视化大屏 → 分析报告**

### 小组与分工

| 姓名 | 角色 | 学号 | 认领模块 | 职责 |
| --- | --- | --- | --- | --- |
| 刘希泽 | 组长 | 202410760109 | C（Spark SQL 分析与 MLlib 建模）+ 统筹验收 | 把控整体进度、统一检查返修、最终分工编撰署名 |
| 刘烁 | 组员 | 202410760104 | A（数据采集与 HDFS 存储） | 采集、清洗、数据质量报告、HDFS 两种导入 |
| 邓天航 | 组员 | 202410760110 | B（Hive 数仓与 MapReduce 统计） | 四层数仓、MapReduce 统计、HBase 操作 |
| 赵旭 | 组员 | 202410760102 | D（Azkaban 调度与可视化展示） | 工作流调度、ECharts 大屏、分析报告 |

> 核心模块（架构、数仓、建模、调度）由组长与主导者把控质量；可独立验收的模块由各组员包干。最终按实际贡献分工编撰署名。

## 二、协作方式（重要，先读）

本项目采用「**核心我主导 + 队友分工包干 + 统一检查返修**」的混合模式：

- 硬骨头模块（架构、数仓、建模、调度）由主导者完成，保证质量统一；
- 可独立验收的模块（数据采集、可视化、手册记录）由队友认领；
- 所有成果统一上传到本仓库，主导者按《质量标准与验收规范》检查，出具返修意见；
- 最终成果按实际贡献分工编撰署名。

**开始之前，请务必按顺序阅读：**

1. `prompts/00_START_HERE_通用前言_开工前先发给你的WorkBuddy.md` — 目标、边界、检索要求、求助与沉淀（**含开工前发什么给 WorkBuddy 的清单**）
2. `prompts/01_质量标准与验收规范_开工前发给你的WorkBuddy.md` — 验收红线
3. 你本人那份分工提示词（`prompts/02`~`05`，文件名带你的名字）
4. `prompts/06_实践记录手册写作规范_每次课发给你的WorkBuddy.md` — 每次课后写手册必须遵守

> 一句话：**`prompts/` 里 00~06 的文件，都是要发给你自己的 WorkBuddy 的；`reviews/` 是组长用的，不用发。**

## 三、目录结构

```
.
├── README.md                            本文件
├── prompts/                             ★ 要发给队友 WorkBuddy 的全部文件（按 00~06 顺序）
│   ├── 00_START_HERE_通用前言_开工前先发给你的WorkBuddy.md          （所有人第 1 份）
│   ├── 01_质量标准与验收规范_开工前发给你的WorkBuddy.md             （所有人第 2 份）
│   ├── 02_刘烁_认领模块A_数据采集与HDFS存储_发给你的WorkBuddy.md
│   ├── 03_邓天航_认领模块B_Hive数仓与MapReduce统计_发给你的WorkBuddy.md
│   ├── 04_刘希泽_组长认领模块C_SparkSQL分析与MLlib建模_发给你的WorkBuddy.md
│   ├── 05_赵旭_认领模块D_Azkaban调度与可视化展示_发给你的WorkBuddy.md
│   └── 06_实践记录手册写作规范_每次课发给你的WorkBuddy.md           （写手册前发）
├── reviews/                             组长检查用（不用发给队友）
│   ├── 00_返修意见模板_组长检查用.md
│   └── YYYYMMDD_模块_检查记录.md
├── docs/
│   ├── 共享SOP仓库/                      踩坑经验共享（队友沉淀，可发 WorkBuddy 参考）
│   └── 项目文档/
├── data/                         数据（原始 / 清洗后，大文件用 Git LFS 或外链）
├── spider/                       采集脚本
├── hdfs/                         HDFS 导入脚本 + Java API 示例
├── hive/                         数仓建表与 ETL SQL
├── mapreduce/                    MapReduce 作业
├── spark/
│   ├── sql/                      Spark SQL 分析
│   └── mllib/                    聚类 / 分类模型
├── hbase/                        HBase 表设计与读写
├── azkaban/                      工作流定义
├── web/                          Flask + ECharts 大屏
├── report/                       分析报告与图表
└── manual/                       实践课程记录手册（每人一篇 / 每课一篇）
```

## 四、环境基线（对齐《软件安装与配置指南》）

| 组件 | 版本 / 配置 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5 live server |
| JDK | openjdk-11（Hadoop/Spark）、openjdk-8（HBase 配套） |
| Hadoop | 3.4.2，安装路径 `/opt/hadoop` |
| 集群节点 | node1(192.168.56.11)、node3(192.168.56.13) + lab-base |
| ZooKeeper | 外部 ZooKeeper |
| HBase | 分布式模式，`hdfs://node1:9000/demo/hbase` |
| Spark | Spark 3.x（兼容 Hadoop 3.4） |
| Hive | 匹配 Hadoop 3.4.2 |

## 五、关键日期

| 日期 | 内容 |
| --- | --- |
| 12/13 | 开班、分组、选题、Hadoop 架构、HDFS Java API |
| 12/19 | MapReduce、Hive/HBase、Azkaban、Spark 集群部署 |
| 12/20 | 分组项目初验和讲评 |
| 12/26 | 项目整合和指导 |
| 12/27 | 项目答辩 |
