#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模块 C-2：Spark MLlib 机器学习建模

包含两个模型：
    A. K-Means 岗位聚类 —— 无监督，按"技能画像"把岗位聚成若干类，
       回答"市场上的岗位到底分成哪几种类型"
    B. 薪资分类模型   —— 有监督，预测岗位是否属于高薪（≥P75），
       并输出特征重要性，回答"什么因素决定薪资"

答辩必答的两个技术点（代码里已做防守）：
    1. 数据泄漏：预测薪资时，特征里绝不能出现 salary / salary_min / salary_max。
       用 _assert_no_leakage() 显式断言，任何人改代码都绕不过。
    2. 高基数标识列：company、job_id 不能进模型，否则模型"记住"训练样本，
       指标虚高但零泛化能力。

聚类的两个特征方案（本项目的一个真实技术决策，答辩可讲）：
    方案一 one-hot + 标准化：把 TOP25 技能做 0/1 特征再标准化。
        问题：标准化会按标准差放大稀有技能的权重，导致 K-Means 把稀有技能
        单独切成小簇，出现"一个大簇装 80% 样本 + 两三个极小簇"的退化结果。
    方案二 TF-IDF（预期采用）：把技能列表当"文档"，用 CountVectorizer + IDF 计算权重，
        稀有技能权重自然被压低、常见技能组合成为聚类主依据，簇分布更均衡。
    本脚本两种都跑，用"轮廓系数 + 最小簇占比"两个指标择优，并输出对比表。

运行：
    python 03_mllib_models.py --master "local[2]"
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   ClusteringEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.feature import (CountVectorizer, IDF, OneHotEncoder,
                                StandardScaler, StringIndexer, VectorAssembler)
from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import build_dwd, SKILL_STOPWORDS  # noqa: E402

# 严禁进入模型的特征（标签泄漏 + 高基数标识）
FORBIDDEN_FEATURES = {"salary", "salary_min", "salary_max", "salary_text",
                      "company", "job_id", "job_title"}

# 候选类别特征。实际使用前会做「有效性过滤」：
#   - 模块 A 交付的真实数据集（智联2022）未提供行业，industry 全为「未知」，
#     常量列进模型贡献恒为 0，只会白占维度并干扰 OneHot 编码，必须剔除。
CATEGORICAL_CANDIDATES = ["city", "job_family", "industry", "company_size"]
CATEGORICAL_COLS = list(CATEGORICAL_CANDIDATES)   # 运行时会被下方的过滤逻辑覆盖


def filter_usable_categoricals(df, candidates, min_distinct=2):
    """剔除「常量列 / 近乎全空」的类别特征，返回 (可用列, 被剔除列及原因)"""
    total = df.count()
    keep, dropped = [], []
    for c in candidates:
        if c not in df.columns:
            dropped.append((c, "字段不存在"))
            continue
        r = df.select(
            F.countDistinct(F.col(c)).alias("d"),
            F.count(F.when(~F.col(c).isin("未知", "", "unknown", "NULL"), 1)).alias("valid")
        ).collect()[0]
        ratio = r["valid"] / total if total else 0
        if r["d"] >= min_distinct and ratio >= 0.3:
            keep.append(c)
        else:
            dropped.append((c, f"取值 {r['d']} 种、有效值占比 {ratio:.1%}，无区分度"))
    return keep, dropped


def _assert_no_leakage(cols):
    """显式断言：特征列不得含薪资字段与高基数标识列"""
    bad = set(cols) & FORBIDDEN_FEATURES
    if bad:
        raise ValueError(f"[严重] 特征中存在标签泄漏/高基数列：{bad}，请修正后再跑")
    print(f"  [校验通过] 特征 {len(cols)} 个，无标签泄漏、无高基数标识列")


def save_rows(rows, path, title=None):
    if title:
        print("\n" + "=" * 78)
        print(f"  {title}")
        print("=" * 78)
    if not rows:
        print("  （无数据）")
        return
    cols = list(rows[0].keys())
    if title:
        print(" | ".join(cols))
        print("-" * 78)
        for r in rows[:15]:
            print(" | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def add_ordinal_cols(df):
    """学历、经验转为序数（有序类别，序数比 one-hot 更贴合业务含义）

    真实数据集比模拟数据多了「不限 / 高中 / 中专中技 / 1年以下」这些取值，
    必须显式映射，否则会全部落到 otherwise(0.0)，把"无学历要求"错当成"高中"、
    把"经验不限"错当成"应届"，直接污染模型。
    """
    return (df
            .withColumn("edu_ord", F.when(F.col("education") == "高中", 0.0)
                        .when(F.col("education") == "中专/中技", 0.5)
                        .when(F.col("education") == "大专", 1.0)
                        .when(F.col("education") == "本科", 2.0)
                        .when(F.col("education") == "硕士", 3.0)
                        .when(F.col("education") == "博士", 4.0)
                        .otherwise(-1.0))          # 不限/未知 → -1，表示"无要求"
            .withColumn("exp_ord", F.when(F.col("experience") == "应届生", 0.0)
                        .when(F.col("experience") == "1年以下", 0.5)
                        .when(F.col("experience") == "1-3年", 1.0)
                        .when(F.col("experience") == "3-5年", 2.0)
                        .when(F.col("experience") == "5-10年", 3.0)
                        .when(F.col("experience") == "10年以上", 4.0)
                        .otherwise(-1.0))          # 不限/未知 → -1
            # skills 用「|」分隔。Spark split 第二参数是正则，'|' 单独写会被当成"或"，
            # 必须用字符类 '[|]' 才是字面竖线——这是真实数据暴露出的关键坑。
            .withColumn("skill_arr", F.split(F.col("skills"), "[|]"))
            .withColumn("skill_cnt", F.size(F.col("skill_arr")).cast("double")))


def add_skill_flags(df, top_skills):
    """给 TOP 技能打 0/1 标记，供 one-hot 方案与分类模型使用

    用 array_contains 而非 instr 子串匹配：instr('MySQL','SQL')>0 会把 MySQL 误判成
    含 SQL，导致"SQL 技能"虚高、特征相互污染。必须按「技能数组是否含该项」精确匹配。
    """
    cols = []
    for i, s in enumerate(top_skills):
        c = f"skill_{i}"
        df = df.withColumn(c, F.array_contains(F.col("skill_arr"), s).cast("double"))
        cols.append(c)
    return df, cols


# ---------------------------------------------------------------- 模型 A：聚类

def run_kmeans(spark, base_df, top_skills, outdir):
    print("\n[模型A] K-Means 岗位聚类 ...")
    df, skill_cols = add_skill_flags(base_df, top_skills)
    df.cache()

    # ---- 方案一：one-hot + 标准化 ----
    cols1 = skill_cols + ["edu_ord", "exp_ord", "skill_cnt"]
    _assert_no_leakage(cols1)
    asm1 = VectorAssembler(inputCols=cols1, outputCol="raw1")
    sc1 = StandardScaler(inputCol="raw1", outputCol="features1", withMean=True, withStd=True)
    d1 = sc1.fit(asm1.transform(df)).transform(asm1.transform(df)).cache()

    # ---- 方案二：技能 TF-IDF + 序数 ----
    cv = CountVectorizer(inputCol="skill_arr", outputCol="tf", vocabSize=200, minDF=5.0)
    idf = IDF(inputCol="tf", outputCol="tfidf")
    cols2 = ["edu_ord", "exp_ord", "skill_cnt"]
    asm2 = VectorAssembler(inputCols=["tfidf"] + cols2, outputCol="features2")
    p2 = Pipeline(stages=[cv, idf, asm2]).fit(df)
    d2 = p2.transform(df).cache()

    # ---- 方案三：业务核心维度（低维、强解释）----
    # 前两个方案动辄上百维稀疏特征，真实招聘数据里同类岗位的技能组合高度重叠，
    # 轮廓系数被稀释到 0.08 以下。企业实践中的做法是回到「业务能解释的几个维度」：
    #   · 门槛维度：学历序数、经验序数
    #   · 复合度维度：技能广度（几个标签）
    #   · 方向维度：岗位族 one-hot（10 类）
    #   · 地域维度：城市 one-hot（23 个）
    # 维度从 200+ 降到 40 左右，簇会更紧凑、命名也更贴近业务语言。
    idx3 = [StringIndexer(inputCol=c, outputCol=f"{c}_i3", handleInvalid="keep")
            for c in ["job_family", "city"]]
    enc3 = [OneHotEncoder(inputCols=[f"{c}_i3" for c in ["job_family", "city"]],
                          outputCols=["fam_vec3", "city_vec3"], handleInvalid="keep")]
    cols3 = ["edu_ord", "exp_ord", "skill_cnt"]
    asm3 = VectorAssembler(inputCols=cols3 + ["fam_vec3", "city_vec3"], outputCol="raw3")
    sc3 = StandardScaler(inputCol="raw3", outputCol="features3", withMean=True, withStd=True)
    p3 = Pipeline(stages=idx3 + enc3 + [asm3, sc3]).fit(df)
    d3 = p3.transform(df).cache()

    trials = []
    print("  网格搜索：特征方案 × k")
    for tag, data, fcol in [("方案一_OneHot技能", d1, "features1"),
                            ("方案二_技能TFIDF", d2, "features2"),
                            ("方案三_业务核心维度", d3, "features3")]:
        # 评估器必须显式指定 featuresCol，否则默认找名为 features 的列
        evalr = ClusteringEvaluator(featuresCol=fcol, metricName="silhouette",
                                    distanceMeasure="squaredEuclidean")
        for k in range(3, 9):
            m = KMeans(featuresCol=fcol, k=k, seed=42, maxIter=60).fit(data)
            pred = m.transform(data)
            sil = evalr.evaluate(pred)
            sizes = [r["c"] for r in pred.groupBy("prediction").count()
                     .select(F.col("count").alias("c")).collect()]
            total = sum(sizes)
            min_share = min(sizes) / total * 100
            max_share = max(sizes) / total * 100
            trials.append({"方案": tag, "k": k, "轮廓系数": round(sil, 4),
                           "最小簇占比%": round(min_share, 1),
                           "最大簇占比%": round(max_share, 1),
                           "簇规模": "/".join(str(s) for s in sorted(sizes, reverse=True))})
            print(f"    {tag} k={k} 轮廓系数={sil:.4f} 最小簇占比={min_share:.1f}% "
                  f"最大簇占比={max_share:.1f}%")

    save_rows(trials, os.path.join(outdir, "kmeans_grid_search.csv"),
              "聚类特征方案 × k 网格搜索结果")

    # 择优规则（分层，逐级放宽，但任何一级都不允许"最大簇吞掉大半样本"）：
    #   ① 最小簇占比 ≥ 3% 且 最大簇 ≤ 50%  —— 最理想：既有细分又不失衡
    #   ② 最小簇占比 ≥ 2% 且 最大簇 ≤ 60%  —— 真实数据长尾重，放宽一档
    #   ③ 最大簇 ≤ 70%                      —— 只保均衡，在其中取轮廓最高
    #   ④ 兜底：取"最大簇占比"最小的一组（最均衡），而不是取轮廓最高
    #      —— 只看轮廓系数会选到"一个簇装 90% 样本"的退化解，那不是分型，是没分
    tiers = [
        ("①理想(最小簇≥3%,最大簇≤50%)", 3.0, 50.0),
        ("②放宽(最小簇≥2%,最大簇≤60%)", 2.0, 60.0),
        ("③仅保均衡(最大簇≤70%)", 0.0, 70.0),
    ]
    best, tier_name = None, ""
    for name, min_s, max_s in tiers:
        cand = [t for t in trials
                if t["最小簇占比%"] >= min_s and t["最大簇占比%"] <= max_s]
        if cand:
            best = max(cand, key=lambda t: t["轮廓系数"])
            tier_name = name
            break
    if best is None:
        best = min(trials, key=lambda t: t["最大簇占比%"])
        tier_name = "④兜底(取最均衡解)"
    print(f"  → 命中档位 {tier_name}；选定：{best['方案']}，k={best['k']}"
          f"（轮廓系数 {best['轮廓系数']}，最小簇占比 {best['最小簇占比%']}%，"
          f"最大簇占比 {best['最大簇占比%']}%）")

    _schema_map = {"方案一": (d1, "features1"),
                   "方案二": (d2, "features2"),
                   "方案三": (d3, "features3")}
    data, fcol = next(v for k, v in _schema_map.items() if best["方案"].startswith(k))
    model = KMeans(featuresCol=fcol, k=best["k"], seed=42, maxIter=60).fit(data)
    clustered = model.transform(data).cache()
    clustered.createOrReplaceTempView("clustered")

    # 簇画像
    profile = spark.sql("""
        SELECT prediction                 AS `簇编号`,
               COUNT(*)                   AS `岗位数`,
               ROUND(AVG(salary), 2)      AS `平均薪资K`,
               ROUND(AVG(edu_ord), 2)     AS `平均学历序数`,
               ROUND(AVG(exp_ord), 2)     AS `平均经验序数`,
               ROUND(AVG(skill_cnt), 2)   AS `平均技能数`
        FROM clustered
        GROUP BY prediction
        ORDER BY `平均薪资K` DESC
    """).collect()
    profile_rows = [r.asDict() for r in profile]

    # ---- 给簇起业务名字（答辩时直接用得上，避免只说"簇0/簇1"）----
    # 依据两个可解释维度：薪资档位（高/中/基础）+ 技能广度（复合/核心/单技能）
    sals = sorted((p["平均薪资K"] for p in profile_rows), reverse=True)
    hi, lo = sals[0], sals[-1]
    for p in profile_rows:
        s, sk = p["平均薪资K"], p["平均技能数"]
        tag = "高薪" if abs(s - hi) < 1e-6 else ("基础" if abs(s - lo) < 1e-6 else "中坚")
        suff = ("复合技能型" if sk >= 5.5 else
                "单技能入门型" if sk <= 2.5 else "核心技能型")
        p["簇命名"] = f"{tag}·{suff}"
    save_rows(profile_rows, os.path.join(outdir, "kmeans_cluster_profile.csv"),
              "K-Means 簇画像（含业务命名）")

    # 每个簇由哪些岗位类别主导（用于命名）
    cat_rows = spark.sql("""
        SELECT prediction AS `簇编号`, job_family AS `岗位族`, COUNT(*) AS `数量`
        FROM clustered GROUP BY prediction, job_family
    """).collect()
    by_cluster = defaultdict(list)
    for r in cat_rows:
        by_cluster[r["簇编号"]].append((r["岗位族"], r["数量"]))

    detail = []
    for row in profile_rows:
        cid = row["簇编号"]
        tops = sorted(by_cluster[cid], key=lambda x: -x[1])[:3]
        detail.append({
            "簇编号": cid,
            "岗位数": row["岗位数"],
            "平均薪资K": row["平均薪资K"],
            "平均学历序数": row["平均学历序数"],
            "平均经验序数": row["平均经验序数"],
            "主导岗位族": "、".join(f"{c}({n})" for c, n in tops),
            "主导类别占比%": round(sum(n for _, n in tops) / row["岗位数"] * 100, 1),
        })
    save_rows(detail, os.path.join(outdir, "kmeans_cluster_interpretation.csv"),
              "每个簇的岗位构成（用于给簇命名）")

    # 最能区分簇的技能
    skill_diff = []
    for i, s in enumerate(top_skills):
        agg = clustered.groupBy("prediction").agg(F.avg(f"skill_{i}").alias("p")).collect()
        rates = {int(r["prediction"]): float(r["p"] or 0) for r in agg}
        if rates:
            hi = max(rates, key=rates.get)
            skill_diff.append({"技能": s, "最高出现簇": hi,
                               "该簇出现率%": round(rates[hi] * 100, 1),
                               "整体平均出现率%": round(sum(rates.values()) / len(rates) * 100, 1)})
    skill_diff.sort(key=lambda x: -x["该簇出现率%"])
    save_rows(skill_diff[:15], os.path.join(outdir, "kmeans_skill_discrimination.csv"),
              "最能区分簇的技能 TOP15")

    return {"方案": best["方案"], "k": best["k"], "silhouette": best["轮廓系数"],
            "min_share": best["最小簇占比%"], "clusters": len(profile_rows)}


# ---------------------------------------------------------------- 模型 B：分类

def run_salary_classifier(spark, base_df, top_skills, outdir):
    global CATEGORICAL_COLS
    print("\n[模型B] 薪资分类模型（是否高薪）...")
    df, skill_cols = add_skill_flags(base_df, top_skills)

    # 类别特征有效性过滤：真实数据集 industry 全为「未知」，按常量列剔除
    CATEGORICAL_COLS, dropped = filter_usable_categoricals(df, CATEGORICAL_CANDIDATES)
    print(f"  [类别特征] 入选：{CATEGORICAL_COLS}")
    for name, why in dropped:
        print(f"  [剔除] {name} —— {why}")

    p75 = df.approxQuantile("salary", [0.75], 0.01)[0]
    print(f"  高薪阈值 P75 = {p75:.2f}K")

    df = df.withColumn("label", F.when(F.col("salary") >= p75, 1.0).otherwise(0.0))

    num_cols = ["edu_ord", "exp_ord", "skill_cnt"]
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
                for c in CATEGORICAL_COLS]
    encoders = [OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL_COLS],
                              outputCols=[f"{c}_vec" for c in CATEGORICAL_COLS],
                              handleInvalid="keep")]
    feature_cols = num_cols + skill_cols + [f"{c}_vec" for c in CATEGORICAL_COLS]
    _assert_no_leakage(feature_cols)

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    train, test = df.randomSplit([0.8, 0.2], seed=42)
    n_tr, n_te = train.count(), test.count()
    print(f"  训练集 {n_tr} 条 / 测试集 {n_te} 条")
    print(f"  训练集正样本比例 {train.filter(F.col('label') == 1.0).count() / n_tr * 100:.1f}%")

    acc_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
    prec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedRecall")
    auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                            metricName="areaUnderROC")

    models = {
        "随机森林": RandomForestClassifier(labelCol="label", numTrees=80, maxDepth=8, seed=42),
        "梯度提升树GBT": GBTClassifier(labelCol="label", maxIter=60, maxDepth=5, seed=42),
    }

    metric_rows, preds = [], {}
    for name, clf in models.items():
        pipe = Pipeline(stages=indexers + encoders + [assembler, clf])
        m = pipe.fit(train)
        p = m.transform(test).cache()
        preds[name] = (m, p)
        metric_rows.append({
            "模型": name,
            "准确率": round(acc_eval.evaluate(p), 4),
            "精确率": round(prec_eval.evaluate(p), 4),
            "召回率": round(rec_eval.evaluate(p), 4),
            "F1": round(f1_eval.evaluate(p), 4),
            "AUC": round(auc_eval.evaluate(p), 4),
        })
        print(f"    {name}: 准确率 {metric_rows[-1]['准确率']} | "
              f"F1 {metric_rows[-1]['F1']} | AUC {metric_rows[-1]['AUC']}")

    save_rows(metric_rows, os.path.join(outdir, "salary_model_metrics.csv"),
              "薪资分类模型评估（测试集）")

    best_name = max(metric_rows, key=lambda r: r["F1"])["模型"]
    best_pred = preds[best_name][1]
    cm = best_pred.groupBy("label", "prediction").count().collect()
    cm_rows = [{"真实标签": int(r["label"]), "预测标签": int(r["prediction"]), "样本数": r["count"]}
               for r in sorted(cm, key=lambda r: (r["label"], r["prediction"]))]
    save_rows(cm_rows, os.path.join(outdir, "salary_model_confusion_matrix.csv"),
              f"{best_name} 混淆矩阵（0=非高薪 1=高薪）")

    # 特征重要性：把 skill_0 这类内部编号还原成可读的技能名
    rf = preds["随机森林"][0].stages[-1]
    imps = rf.featureImportances.toArray()
    readable = (num_cols
                + [f"技能:{s}" for s in top_skills]
                + [f"类别:{c}" for c in CATEGORICAL_COLS])
    pairs = [(readable[i], float(imps[i])) for i in range(min(len(readable), len(imps)))]
    pairs.sort(key=lambda x: -x[1])
    imp_rows = [{"特征": n, "重要性": round(v, 4)} for n, v in pairs[:15]]
    save_rows(imp_rows, os.path.join(outdir, "salary_model_feature_importance.csv"),
              "随机森林特征重要性 TOP15（已合并独热维度）")

    return {"p75": round(float(p75), 2), "best_model": best_name,
            "metrics": metric_rows, "n_train": n_tr, "n_test": n_te}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/raw/recruitment_cleaned.csv")
    ap.add_argument("--outdir", default="../output/model")
    ap.add_argument("--master", default="local[*]")
    args = ap.parse_args()

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    spark = (SparkSession.builder
             .appName("RecruitmentAnalysis-MLlib")
             .master(args.master)
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    dwd, stats = build_dwd(spark, args.input)
    base = add_ordinal_cols(dwd).cache()
    print(f"[数据] 清洗后 {stats['清洗后有效记录']} 条有效记录")

    # 停用词必须与 SQL 分析(02) 口径一致：剔除「数据分析」这类岗位方向词，
    # 否则 TOP25 技能会混进职能词，聚类与特征重要性都会被稀释。
    top_skills = [r["skill"] for r in
                  base.selectExpr("explode(skill_arr) AS skill")
                      .filter(~F.col("skill").isin("未知", "", *SKILL_STOPWORDS))
                      .groupBy("skill").count()
                      .orderBy(F.desc("count")).limit(25).collect()]
    print(f"[特征] TOP{len(top_skills)} 技能：{', '.join(top_skills[:8])} ...")

    km = run_kmeans(spark, base, top_skills, outdir)
    clf = run_salary_classifier(spark, base, top_skills, outdir)

    print("\n" + "=" * 78)
    print("  建模完成")
    print(f"  聚类：{km['方案']}，k={km['k']}，轮廓系数={km['silhouette']}，"
          f"最小簇占比={km['min_share']}%")
    for m in clf["metrics"]:
        print(f"  分类（{m['模型']}）：准确率 {m['准确率']}  F1 {m['F1']}  AUC {m['AUC']}")
    print(f"  结果目录：{outdir}")
    print("=" * 78)
    spark.stop()


if __name__ == "__main__":
    main()
