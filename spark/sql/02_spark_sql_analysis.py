#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模块 C-1：Spark SQL 多维分析

职责：
    读取模块 A 产出的原始招聘数据（CSV，可来自 HDFS 或本地），清洗后落到 DWD 层，
    用 Spark SQL 完成 6 个核心分析维度 + 2 个附加维度，输出结果表供可视化与报告使用。

对应课程知识点：
    Spark SQL / DataFrame / 临时视图 / 聚合与窗口函数 / UDF / EXPLODE 多值字段

运行：
    spark-submit 02_spark_sql_analysis.py                       # 集群提交
    python 02_spark_sql_analysis.py --write-mode collect        # 本地验证

上集群时把 --write-mode 改成 spark，并把 --input / --outdir 换成 hdfs:// 路径，
结果直接写回 HDFS，供下游 HBase 与可视化读取。
"""
import argparse
import json
import os
import sys

from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import build_dwd, save_result, show_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/raw/recruitment_raw.csv",
                    help="原始数据路径，支持本地路径或 hdfs:// 前缀")
    ap.add_argument("--outdir", default="../output/sql")
    ap.add_argument("--write-mode", default="collect", choices=["collect", "spark"])
    ap.add_argument("--master", default="local[*]")
    args = ap.parse_args()

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    spark = (SparkSession.builder
             .appName("RecruitmentAnalysis-SparkSQL")
             .master(args.master)
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    print(f"[1/4] 读取并清洗原始数据：{args.input}")
    dwd, stats = build_dwd(spark, args.input)

    dwd.cache()
    dwd.createOrReplaceTempView("dwd_job")

    stats.update({
        "覆盖城市数": dwd.select("city").distinct().count(),
        "覆盖岗位类别数": dwd.select("job_category").distinct().count(),
        "薪资均值(K)": round(dwd.agg(F.avg("salary")).first()[0] or 0, 2),
    })
    print("\n  ---- 数据质量与清洗统计 ----")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    with open(os.path.join(outdir, "00_cleaning_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n[2/4] Spark SQL 六个核心分析维度 ...")
    results = {}

    # ① 城市薪资水平 —— 回答"去哪里找工作薪资高"
    df1 = spark.sql("""
        SELECT city                                     AS `城市`,
               COUNT(*)                                 AS `岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`,
               ROUND(PERCENTILE_APPROX(salary, 0.5), 2) AS `中位薪资K`,
               ROUND(MAX(salary), 2)                    AS `最高薪资K`,
               ROUND(MIN(salary), 2)                    AS `最低薪资K`
        FROM dwd_job
        GROUP BY city
        ORDER BY `平均薪资K` DESC
    """)
    results["01_城市薪资水平"] = save_result(df1, outdir, "01_城市薪资水平", args.write_mode)
    show_table("① 各城市岗位薪资水平", results["01_城市薪资水平"])

    # ② 岗位类别分布 —— 回答"哪些岗位需求最大"
    df2 = spark.sql("""
        SELECT job_category                                  AS `岗位类别`,
               COUNT(*)                                      AS `岗位数`,
               ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS `占比百分比`,
               ROUND(AVG(salary), 2)                         AS `平均薪资K`
        FROM dwd_job
        GROUP BY job_category
        ORDER BY `岗位数` DESC
    """)
    results["02_岗位类别分布"] = save_result(df2, outdir, "02_岗位类别分布", args.write_mode)
    show_table("② 岗位类别需求分布", results["02_岗位类别分布"])

    # ③ 学历要求与薪资 —— 回答"学历值不值钱"
    df3 = spark.sql("""
        SELECT education                                AS `学历要求`,
               COUNT(*)                                 AS `岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`,
               ROUND(PERCENTILE_APPROX(salary, 0.5), 2) AS `中位薪资K`
        FROM dwd_job
        GROUP BY education
        ORDER BY `平均薪资K` DESC
    """)
    results["03_学历与薪资"] = save_result(df3, outdir, "03_学历与薪资", args.write_mode)
    show_table("③ 学历要求对薪资的影响", results["03_学历与薪资"])

    # ④ 经验要求与薪资 —— 回答"经验涨薪曲线"
    df4 = spark.sql("""
        SELECT experience                               AS `经验要求`,
               COUNT(*)                                 AS `岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`,
               ROUND(PERCENTILE_APPROX(salary, 0.5), 2) AS `中位薪资K`
        FROM dwd_job
        GROUP BY experience
        ORDER BY `平均薪资K` DESC
    """)
    results["04_经验与薪资"] = save_result(df4, outdir, "04_经验与薪资", args.write_mode)
    show_table("④ 经验要求对薪资的影响", results["04_经验与薪资"])

    # ⑤ 技能需求热度 —— EXPLODE 拆分多值字段，回答"该学什么"
    df5 = spark.sql("""
        SELECT TRIM(skill)                              AS `技能`,
               COUNT(*)                                 AS `需求岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`
        FROM dwd_job
        LATERAL VIEW EXPLODE(SPLIT(skills, ',')) t AS skill
        WHERE TRIM(skill) <> '未知' AND TRIM(skill) <> ''
        GROUP BY TRIM(skill)
        ORDER BY `需求岗位数` DESC
    """)
    results["05_技能需求热度"] = save_result(df5, outdir, "05_技能需求热度", args.write_mode)
    show_table("⑤ 技能需求热度 TOP20", results["05_技能需求热度"], top=20)

    # ⑥ 公司规模与薪资
    df6 = spark.sql("""
        SELECT company_size                             AS `公司规模`,
               COUNT(*)                                 AS `岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`,
               ROUND(PERCENTILE_APPROX(salary, 0.5), 2) AS `中位薪资K`
        FROM dwd_job
        GROUP BY company_size
        ORDER BY `平均薪资K` DESC
    """)
    results["06_公司规模与薪资"] = save_result(df6, outdir, "06_公司规模与薪资", args.write_mode)
    show_table("⑥ 公司规模对薪资的影响", results["06_公司规模与薪资"])

    print("\n[3/4] 附加维度：行业分布 / 发布趋势 ...")

    df7 = spark.sql("""
        SELECT industry                                 AS `行业`,
               COUNT(*)                                 AS `岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`
        FROM dwd_job
        GROUP BY industry
        ORDER BY `岗位数` DESC
    """)
    results["07_行业分布"] = save_result(df7, outdir, "07_行业分布", args.write_mode)
    show_table("⑦ 行业需求分布", results["07_行业分布"])

    df8 = spark.sql("""
        SELECT SUBSTR(publish_date, 1, 7)               AS `月份`,
               COUNT(*)                                 AS `岗位数`,
               ROUND(AVG(salary), 2)                    AS `平均薪资K`
        FROM dwd_job
        GROUP BY SUBSTR(publish_date, 1, 7)
        ORDER BY `月份`
    """)
    results["08_发布趋势"] = save_result(df8, outdir, "08_发布趋势", args.write_mode)
    show_table("⑧ 岗位发布趋势", results["08_发布趋势"])

    print("\n[4/4] 汇总 ...")
    summary = {
        "app": "RecruitmentAnalysis-SparkSQL",
        "spark_version": spark.version,
        "input": args.input,
        "cleaning_stats": stats,
        "dimensions": {k: len(v or []) for k, v in results.items()},
    }
    with open(os.path.join(outdir, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"  完成。结果目录：{outdir}")
    print("=" * 78)
    spark.stop()


if __name__ == "__main__":
    main()
