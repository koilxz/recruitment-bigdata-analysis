#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模拟招聘数据生成器（模块 C 的数据兜底方案）

用途：
    在真实爬虫数据（模块 A）尚未就绪时，生成一份字段结构、分布规律与真实招聘平台
    一致的仿真数据，使 Spark SQL 分析与 MLlib 建模可以独立推进。
    模块 A 的真实数据到位后，只要字段同名，本脚本可整体替换。

设计要点：
    1. 字段严格对齐《项目实施方案》3.2 核心字段设计（11 个字段）
    2. 薪资不是随机数，而是按「岗位类别 × 城市 × 学历 × 经验 × 公司规模」加权生成，
       保证后续分析能得出可解释的结论（否则模型学到的是噪声）
    3. 刻意注入真实世界的脏数据：重复记录、面议薪资、缺失技能、异常薪资区间、
       薪资文本格式不统一 —— 目的是让清洗环节成为真实工作，也为实践手册提供
       "遇到的问题"素材
    4. 全程仅用标准库，无第三方依赖，任何环境可直接运行

用法：
    python 01_generate_mock_data.py --rows 15000 --out ../data/raw/recruitment_raw.csv
"""
import argparse
import csv
import os
import random
from datetime import date, timedelta

# ---------------------------------------------------------------- 基础字典

# 城市及其薪资系数（一线 1.0 以上，新一线 0.85 左右，二线以下更低）
CITIES = {
    "北京": 1.00, "上海": 0.99, "深圳": 0.97, "杭州": 0.93, "广州": 0.88,
    "成都": 0.80, "武汉": 0.78, "南京": 0.82, "西安": 0.74, "苏州": 0.79,
    "长沙": 0.72, "合肥": 0.70,
}

# 岗位类别 -> (基准月薪 K, 该类岗位的技能池)
JOB_CATEGORIES = {
    "大数据开发工程师": (22, ["Hadoop", "Spark", "Hive", "HBase", "Kafka", "Flink", "Scala", "Java", "SQL", "Linux"]),
    "数据分析师":       (14, ["SQL", "Python", "Excel", "Tableau", "Hive", "统计学", "PowerBI", "业务分析"]),
    "算法工程师":       (30, ["Python", "机器学习", "深度学习", "TensorFlow", "PyTorch", "推荐系统", "NLP", "数学建模"]),
    "数据挖掘工程师":   (25, ["Python", "Spark", "特征工程", "机器学习", "SQL", "数据清洗", "XGBoost"]),
    "Java开发工程师":   (18, ["Java", "Spring", "MySQL", "Redis", "微服务", "MyBatis", "Maven"]),
    "前端开发工程师":   (16, ["JavaScript", "Vue", "React", "HTML", "CSS", "Webpack", "TypeScript"]),
    "测试工程师":       (13, ["自动化测试", "Selenium", "接口测试", "JMeter", "Python", "Postman"]),
    "运维工程师":       (15, ["Linux", "Shell", "Docker", "Kubernetes", "Ansible", "Zabbix", "Nginx"]),
    "产品经理":         (19, ["需求分析", "原型设计", "Axure", "数据分析", "用户研究", "项目管理"]),
    "机器学习工程师":   (28, ["Python", "PyTorch", "模型部署", "特征工程", "Docker", "机器学习", "MLOps"]),
}

EDUCATIONS = ["大专", "本科", "本科", "本科", "硕士", "硕士", "博士", "不限"]  # 本科占比最高，贴近真实
EDU_MULT = {"大专": 0.80, "本科": 1.00, "硕士": 1.18, "博士": 1.35, "不限": 0.88}

EXPERIENCES = ["应届生", "1-3年", "3-5年", "5-10年", "10年以上", "不限"]
EXP_MULT = {"应届生": 0.72, "1-3年": 1.00, "3-5年": 1.30, "5-10年": 1.65, "10年以上": 1.95, "不限": 0.95}

INDUSTRIES = ["互联网", "电子商务", "金融科技", "企业服务", "教育培训", "医疗健康", "智能制造", "游戏"]

COMPANY_SIZE_MULT = {
    "少于50人": 0.85, "50-150人": 0.92, "150-500人": 1.00,
    "500-2000人": 1.08, "2000人以上": 1.15,
}

CITY_PREFIX = ["星海", "云图", "智联", "博远", "天启", "恒瑞", "锐思", "中科", "汇通", "维沃",
               "商汤", "智谱", "悟空", "飞轮", "蓝鲸", "数联", "极光", "元启", "擎苍", "安泰"]
COMPANY_SUFFIX = ["科技有限公司", "网络科技有限公司", "信息技术有限公司", "数据科技有限公司",
                  "软件有限公司", "智能科技有限公司"]


def _salary_to_text(lo, hi, rng):
    """把数值薪资渲染成平台上常见的多种文本格式（模拟格式不统一）"""
    style = rng.choices(
        ["K区间", "K区间13薪", "万区间", "千区间", "无K简写"],
        weights=[55, 20, 10, 8, 7], k=1
    )[0]
    if style == "K区间":
        return f"{lo}K-{hi}K"
    if style == "K区间13薪":
        return f"{lo}K-{hi}K·13薪"
    if style == "万区间":
        return f"{lo / 10:.1f}万-{hi / 10:.1f}万"
    if style == "千区间":
        return f"{lo * 1000}-{hi * 1000}元"
    return f"{lo}-{hi}K"


def generate(rows, seed=20261213):
    rng = random.Random(seed)
    today = date(2026, 12, 13)
    start = today - timedelta(days=42)  # 近 6 周内发布

    records = []
    for i in range(rows):
        category = rng.choice(list(JOB_CATEGORIES.keys()))
        base, skill_pool = JOB_CATEGORIES[category]

        city = rng.choices(list(CITIES.keys()), weights=[18, 16, 15, 11, 9, 8, 6, 5, 4, 4, 2, 2], k=1)[0]
        edu = rng.choice(EDUCATIONS)
        exp = rng.choice(EXPERIENCES)
        size = rng.choices(list(COMPANY_SIZE_MULT.keys()), weights=[12, 22, 28, 22, 16], k=1)[0]
        industry = rng.choice(INDUSTRIES)

        # 薪资 = 岗位基准 × 城市 × 学历 × 经验 × 规模 × 个体噪声
        exp_mult = EXP_MULT[exp] * rng.uniform(0.92, 1.08)
        mid = (base * CITIES[city] * EDU_MULT[edu] * exp_mult
               * COMPANY_SIZE_MULT[size] * rng.uniform(0.85, 1.15))
        # 薪资带宽：区间一般是中位数的 ±25% 左右
        lo = max(3, int(round(mid * rng.uniform(0.72, 0.86))))
        hi = max(lo + 2, int(round(mid * rng.uniform(1.14, 1.35))))

        if rng.random() < 0.02:      # 2% 薪资写"面议"，后续清洗需剔除
            salary_text = "面议"
        else:
            salary_text = _salary_to_text(lo, hi, rng)

        # 技能：3~5 个，从该岗位技能池抽取
        k = rng.randint(3, 5)
        skills = rng.sample(skill_pool, k) if k <= len(skill_pool) else skill_pool[:]
        skills_text = ",".join(skills)

        rec = {
            "job_id": f"J{today.strftime('%Y%m%d')}{i + 1:06d}",
            "job_title": category if rng.random() < 0.5 else f"{rng.choice(['高级', '资深', '初级', ''])}{category}",
            "company": f"{rng.choice(CITY_PREFIX)}{rng.choice(COMPANY_SUFFIX)}",
            "city": city,
            "salary_text": salary_text,
            "education": edu,
            "experience": exp,
            "skills": skills_text,
            "industry": industry,
            "publish_date": (start + timedelta(days=rng.randint(0, 41))).isoformat(),
            "company_size": size,
        }
        records.append(rec)

    # ---------------- 刻意注入脏数据（模拟真实采集结果） ----------------
    dirty = []

    # 1) 3% 重复记录（同 job_id + company + city 完全重复）
    for _ in range(int(rows * 0.03)):
        dirty.append(dict(rng.choice(records)))

    # 2) 1.5% 技能缺失
    for _ in range(int(rows * 0.015)):
        r = dict(rng.choice(records))
        r["skills"] = ""
        dirty.append(r)

    # 3) 1% 学历缺失
    for _ in range(int(rows * 0.01)):
        r = dict(rng.choice(records))
        r["education"] = ""
        dirty.append(r)

    # 4) 0.8% 薪资异常（下限倒挂上限，或极端高值），用于验证异常值检测
    for _ in range(int(rows * 0.008)):
        r = dict(rng.choice(records))
        if rng.random() < 0.5:
            r["salary_text"] = "30K-8K"          # 上下界倒挂
        else:
            r["salary_text"] = "300K-500K"       # 明显异常高值
        dirty.append(r)

    records.extend(dirty)
    rng.shuffle(records)
    return records


FIELDS = ["job_id", "job_title", "company", "city", "salary_text",
          "education", "experience", "skills", "industry",
          "publish_date", "company_size"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=15000, help="生成的有效记录条数（脏数据额外追加）")
    ap.add_argument("--out", default="../data/raw/recruitment_raw.csv")
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    records = generate(args.rows, args.seed)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(records)

    print(f"[OK] 已生成模拟招聘数据：{out}")
    print(f"     基础记录 {args.rows} 条 + 注入脏数据后共 {len(records)} 条")
    print(f"     字段：{', '.join(FIELDS)}")
    print(f"     城市 {len(CITIES)} 个 / 岗位类别 {len(JOB_CATEGORIES)} 类 / 行业 {len(INDUSTRIES)} 个")


if __name__ == "__main__":
    main()
