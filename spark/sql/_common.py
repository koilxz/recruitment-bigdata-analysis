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
from pyspark.sql.types import StructType, StructField, DoubleType, StringType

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

# ------------------------------------------------------------ 岗位族归并
# 为什么需要：真实数据集（智联2022）的职位名有 3145 种（"高级数据分析师""数据分析专员"
# "Data Scientist"…），直接 GROUP BY 会得到 3000+ 行、无法解读。方案里的分析目标是
# 「岗位族/方向」而非具体头衔，故按关键词归并为 9 个职能族。
# 规则顺序 = 优先级：越具体的族写在前面（"临床数据分析"要先命中统计族，不能被"数据分析"抢走）。
JOB_FAMILY_RULES = [
    ("AI算法", ["算法", "机器学习", "深度学习", "人工智能", "数据科学家", "datascientist",
                "nlp", "自然语言", "计算机视觉", "建模专家"]),
    ("大数据开发", ["大数据", "hadoop", "spark", "数据开发", "etl", "数仓", "数据仓库",
                    "dataengineer", "hive", "flink", "kafka",
                    "数据工程师", "数据处理", "数据建模", "数据库", "数据研发"]),
    ("数据治理", ["数据治理", "元数据", "数据质量", "主数据", "数据标准", "数据资产", "数据管理"]),
    ("数据挖掘", ["挖掘", "datamining"]),
    ("量化金融", ["量化", "风控", "风险", "期货", "投资", "金融", "risk", "quant", "精算", "证券"]),
    ("统计生物统计", ["统计", "sas", "生物统计", "biostat", "临床数据", "临床试验", "医学", "医药"]),
    ("数据专员入门", ["专员", "助理", "文员", "录入", "实习", "管培"]),
    ("数据分析", ["数据分析", "分析师", "分析", "analyst", "bi", "商业分析", "业务分析",
                  "经营分析", "运营分析", "市场分析", "销售分析", "报表"]),
    # 放在「数据分析」之后：这样"数据分析研究员"优先归数据分析族，
    # 而"市场研究员""行业研究员"因不含"分析"才会落到本族。
    ("市场行业研究", ["市场研究", "行业研究", "产业研究", "调研", "情报",
                      "研究员", "研究经理", "咨询"]),
]
JOB_FAMILY_DEFAULT = "其他数据岗"


def to_job_family(title):
    """把具体职位名归并为岗位族（供 GROUP BY / 聚类 / 词云统一口径）"""
    if not title:
        return JOB_FAMILY_DEFAULT
    t = str(title).lower()
    for family, kws in JOB_FAMILY_RULES:
        if any(k in t for k in kws):
            return family
    return JOB_FAMILY_DEFAULT


to_job_family_udf = F.udf(to_job_family, StringType())

# ------------------------------------------------------------ 技能停用词
# 真实数据集的「岗位标签」字段把"岗位方向"和"具体技能"混在一起：
# 既有 SQL / Python / Hadoop，也有「数据分析」「数据挖掘」「商业数据分析」这类职能词。
# 做"该学什么技能"的分析时，职能词必须剔除——否则 Top1 永远是「数据分析」，
# 既无信息量，也不是可学习的技能。这份停用词表就是为企业级技能词云服务的。
SKILL_STOPWORDS = {
    "数据分析", "数据挖掘", "大数据分析", "大数据开发", "大数据",
    "商业数据分析", "市场数据分析", "运营数据分析", "经营数据分析", "销售数据分析",
    "临床数据分析", "数据统计分析", "数据处理", "数据统计", "数据管理",
    "行业分析", "需求分析", "业务分析", "报表",
}

# 合法薪资区间（月薪 K）：低于 3K 或高于 300K 视为异常
SALARY_LOW, SALARY_HIGH = 3.0, 300.0


def _looks_prepared(df):
    """判断是否已是「A 模块清洗结果」形态

    注意：Spark 读 CSV 时所有列默认都是 string，不能用 dtypes 判断，
    必须按列名组合判断（方案约定的标准字段：salary_min/salary_max/salary_avg 三件套）。
    """
    need = {"salary_min", "salary_max", "salary_avg"}
    return need.issubset(set(df.columns))


def build_dwd(spark, path):
    """读取原始数据并清洗，返回 (清洗后DataFrame, 统计字典)

    兼容两种输入形态（这是模块 A 交付真实数据后做的适配）：
        形态一「原始爬虫文本」：有 salary_text（如 "1.5万-3万"），需脚本解析
        形态二「A 模块清洗结果」：直接给 salary_min/salary_max/salary_avg 数值列
    两种形态走同一套校验口径，保证分析与建模的记录数一致。

    清洗规则：
        1. 薪资解析/读取为数值，解析失败（含"面议"）剔除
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

    # ---- 自适应：优先用 A 模块已折算好的数值列，否则解析 salary_text ----
    if _looks_prepared(raw):
        salary_source = "A模块已折算列(salary_min/salary_max)，单位由「元」统一折算为「K」"
        # 模块 A 交付的数据薪资单位是「元」（如 15000），而本项目分析口径统一用「K」，
        # 这里显式 ÷1000 换算，避免后续阈值（3K~300K）与展示标签（平均薪资K）错位。
        parsed = (raw
                  .withColumn("salary_min", F.col("salary_min").cast("double") / 1000.0)
                  .withColumn("salary_max", F.col("salary_max").cast("double") / 1000.0)
                  .withColumn("salary_avg", F.col("salary_avg").cast("double") / 1000.0))
    elif "salary_text" in raw.columns:
        salary_source = "原始文本(salary_text)脚本解析"
        parsed = (raw
                  .withColumn("sal", parse_salary_udf(F.col("salary_text")))
                  .withColumn("salary_min", F.col("sal").getField("lo"))
                  .withColumn("salary_max", F.col("sal").getField("hi"))
                  .drop("sal"))
    else:
        raise ValueError(
            f"无法识别薪资字段。现有列：{raw.columns}\n"
            f"需要 salary_avg（数值）或 salary_text（文本）之一。")

    salary_unparsed = parsed.filter(F.col("salary_min").isNull()).count()

    cleaned = (parsed
               .filter(F.col("salary_min").isNotNull())
               .filter((F.col("salary_min") >= SALARY_LOW) &
                       (F.col("salary_max") <= SALARY_HIGH))
               .withColumn("salary", F.round((F.col("salary_min") + F.col("salary_max")) / 2, 2))
               .withColumn("job_category", F.regexp_replace(
                   F.col("job_title"), "^(高级|资深|初级|中级|应届)", ""))
               .withColumn("job_family", to_job_family_udf(F.col("job_title")))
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
        "薪资来源": salary_source,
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
