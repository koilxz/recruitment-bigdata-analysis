#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模块 C 公共代码：数据读取、清洗、结果输出

为什么单独抽出这个模块：
    Spark SQL 分析(02) 与 MLlib 建模(03) 必须基于完全相同的清洗口径，
    否则"分析里 10000 条、模型里 9800 条"会被老师追问。公共化的目的是
    保证两处口径一致，且清洗规则只维护一份。
"""
import csv
import os

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, DoubleType

# ------------------------------------------------------------------ 薪资解析

SALARY_SCHEMA = StructType([
    StructField("lo", DoubleType(), True),
    StructField("hi", DoubleType(), True),
])


def parse_salary(text):
    """把各种薪资文本统一解析为 (下限K, 上限K)

    覆盖的真实格式：
        "15K-25K" / "15K-25K·13薪" / "1.5万-2.5万" / "8000-12000元"
        "15-25K" / "面议" / 上下界倒挂的脏数据
    """
    if text is None:
        return None, None
    s = str(text).strip().replace(" ", "").replace("，", ",")
    if not s or s in ("面议", "薪资面议", "None", "nan"):
        return None, None

    s = s.split("·")[0].split("薪")[0]          # 去掉 "·13薪" 之类的后缀

    unit = 1.0
    if "万" in s:
        unit = 10.0                             # 1万/月 = 10K
    elif "元" in s:
        unit = 0.001                            # 8000元 = 8K

    s = (s.replace("万", "").replace("元", "")
          .replace("K", "").replace("k", "").replace("/月", ""))
    parts = [p for p in s.replace("—", "-").replace("~", "-").split("-") if p.strip()]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None, None

    if len(nums) == 1:
        lo = hi = nums[0]
    elif len(nums) >= 2:
        lo, hi = nums[0], nums[1]
    else:
        return None, None

    lo, hi = lo * unit, hi * unit
    if lo <= 0 or hi <= 0:
        return None, None
    if lo > hi:                                  # 上下界倒挂 -> 采集异常
        return None, None
    return float(lo), float(hi)


parse_salary_udf = F.udf(parse_salary, SALARY_SCHEMA)

# 合法薪资区间（月薪 K）：低于 3K 或高于 300K 视为异常
SALARY_LOW, SALARY_HIGH = 3.0, 300.0


def build_dwd(spark, path):
    """读取原始数据并清洗，返回 (清洗后DataFrame, 统计字典)

    清洗规则：
        1. 薪资文本解析为数值，解析失败（含"面议"）剔除
        2. 薪资数值超出 [3K, 300K] 的异常值剔除
        3. job_id + company + city 联合去重
        4. 技能、学历缺失统一填 "未知"，不丢样本
        5. job_title 去掉"高级/资深/初级/中级/应届"前缀得到岗位类别
    """
    raw = (spark.read
           .option("header", True)
           .option("encoding", "UTF-8")
           .option("multiLine", True)
           .option("escape", '"')
           .csv(path))

    raw_count = raw.count()

    parsed = (raw
              .withColumn("sal", parse_salary_udf(F.col("salary_text")))
              .withColumn("salary_min", F.col("sal").getField("lo"))
              .withColumn("salary_max", F.col("sal").getField("hi"))
              .drop("sal"))

    salary_unparsed = parsed.filter(F.col("salary_min").isNull()).count()

    cleaned = (parsed
               .filter(F.col("salary_min").isNotNull())
               .filter((F.col("salary_min") >= SALARY_LOW) &
                       (F.col("salary_max") <= SALARY_HIGH))
               .withColumn("salary", F.round((F.col("salary_min") + F.col("salary_max")) / 2, 2))
               .withColumn("job_category", F.regexp_replace(
                   F.col("job_title"), "^(高级|资深|初级|中级|应届)", ""))
               .withColumn("skills", F.when(
                   F.col("skills").isNull() | (F.trim(F.col("skills")) == ""),
                   F.lit("未知")).otherwise(F.col("skills")))
               .withColumn("education", F.when(
                   F.col("education").isNull() | (F.trim(F.col("education")) == ""),
                   F.lit("未知")).otherwise(F.col("education"))))

    before_dedup = cleaned.count()
    cleaned = cleaned.dropDuplicates(["job_id", "company", "city"])
    after_dedup = cleaned.count()

    stats = {
        "原始记录数": raw_count,
        "薪资无法解析(含面议)": salary_unparsed,
        "去重前": before_dedup,
        "重复记录剔除": before_dedup - after_dedup,
        "清洗后有效记录": after_dedup,
        "有效记录占比(%)": round(after_dedup / raw_count * 100, 2) if raw_count else 0.0,
    }
    return cleaned, stats


# ------------------------------------------------------------------ 输出工具

def save_result(df, out_dir, name, write_mode="collect"):
    """保存聚合结果

    collect 模式：结果表都是聚合后的小表，拉到 Driver 用标准库写 CSV，
                 规避 Windows 无 winutils.exe 时 Hadoop 本地写入报错的问题。
    spark 模式：  df.write 走 Spark，上集群写 HDFS 时使用。
    """
    if write_mode == "spark":
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(
            os.path.join(out_dir, name))
        print(f"  [写入] {name}")
        return None

    rows = [r.asDict() for r in df.collect()]
    if not rows:
        print(f"  [空结果] {name}")
        return rows
    path = os.path.join(out_dir, f"{name}.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  [结果] {name}.csv  ({len(rows)} 行)")
    return rows


def show_table(title, rows, top=12):
    """把结果打印到控制台，作为运行日志与答辩截图素材"""
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)
    if not rows:
        print("  （无数据）")
        return
    cols = list(rows[0].keys())
    print(" | ".join(cols))
    print("-" * 78)
    for r in rows[:top]:
        vals = []
        for c in cols:
            v = r[c]
            vals.append(f"{v:.2f}" if isinstance(v, float) else str(v))
        print(" | ".join(vals))
    if len(rows) > top:
        print(f"  ... 共 {len(rows)} 行")
