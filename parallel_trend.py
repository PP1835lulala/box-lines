# -*- coding: utf-8 -*-
"""跨境电商综试区 DID 平行趋势检验（事件研究法）：ROA，公司+年份双向FE，公司聚类"""
import numpy as np, pandas as pd, pyreadstat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 综试区城市与获批年份（前四批） ----------
PILOT = {
    2015: ["杭州"],
    2016: ["天津", "上海", "重庆", "合肥", "郑州", "广州", "成都", "大连",
           "宁波", "青岛", "深圳", "苏州"],
    2018: ["北京", "呼和浩特", "沈阳", "长春", "哈尔滨", "南京", "南昌", "武汉",
           "长沙", "南宁", "海口", "贵阳", "昆明", "西安", "兰州", "厦门",
           "唐山", "无锡", "威海", "珠海", "东莞", "义乌"],
    2019: ["石家庄", "太原", "赤峰", "抚顺", "营口", "盘锦", "绥芬河", "徐州",
           "南通", "连云港", "淮安", "盐城", "宿迁", "温州", "绍兴", "芜湖",
           "福州", "泉州", "赣州", "济南", "烟台", "临沂", "洛阳", "襄阳"],
}
city2year = {c: y for y, cs in PILOT.items() for c in cs}

# ---------- 读取数据 ----------
df, meta = pyreadstat.read_dta(r"C:\Users\Zpphz\Desktop\上市公司 控制变量_剔除金融剔除ST或PT已缩尾(2).dta")
df["city"] = df["所属城市"].astype(str).str.strip().str.rstrip("市区").str.rstrip("市")
df["policy_year"] = df["city"].map(city2year)
df["treat"] = df["policy_year"].notna().astype(int)
n_treat = df.loc[df.policy_year.notna(), "stkcd"].nunique()
print(f"处理组公司数: {n_treat}, 处理组观测: {df['treat'].sum()}")

df = df[["stkcd", "year", "ROA", "treat", "policy_year", "Size", "Lev", "Growth"]].dropna()
df["rel"] = np.where(df["treat"] == 1, df["year"] - df["policy_year"], np.nan)

# ---------- 事件时间虚拟变量（k = -7..5，基准 k = -1） ----------
KMIN, KMAX = -7, 5
for k in range(KMIN, KMAX + 1):
    if k == -1:
        continue
    col = f"ev_{'m' if k < 0 else 'p'}{abs(k)}"
    df[col] = ((df["rel"] == k) | ((k == KMAX) & (df["rel"] > KMAX)) |
               ((k == KMIN) & (df["rel"] < KMIN))).fillna(False).astype(int)
EV = [f"ev_{k[0]}{k[1:]}" for k in []]
ev_cols = [f"ev_{'m' if k<0 else 'p'}{abs(k)}" for k in range(KMIN, KMAX+1) if k != -1]
controls = ["Size", "Lev", "Growth"]

# ---------- 双向固定效应：FWL 交替去均值 ----------
def demean(df, cols, g1, g2, tol=1e-10, max_iter=60):
    out = df[cols].astype(float).copy()
    m1 = df.groupby(g1)[cols].transform("mean")
    m2 = df.groupby(g2)[cols].transform("mean")
    gm = df[cols].mean()
    for _ in range(max_iter):
        delta = out.copy()
        out = out - (m1 - gm)
        m1 = df.assign(**{c: out[c] for c in cols}).groupby(g1)[cols].transform("mean")
        out = out - (m2 - gm)
        m2 = df.assign(**{c: out[c] for c in cols}).groupby(g2)[cols].transform("mean")
        out = out + gm
        if (delta - out).abs().max().max() < tol:
            break
    return out

Xcols = ev_cols + controls
Y = demean(df, ["ROA"], "stkcd", "year")["ROA"].values
X = demean(df, Xcols, "stkcd", "year").values
n, kx = X.shape
beta, *_ = np.linalg.lstsq(X, Y, rcond=None)

resid = Y - X @ beta
# 公司聚类稳健标准误
G = pd.factorize(df["stkcd"])[0]
ng = G.max() + 1
XtX_inv = np.linalg.pinv(X.T @ X)
S = np.zeros((kx, kx))
for g in range(ng):
    idx = G == g
    ug = X[idx].T @ resid[idx]
    S += np.outer(ug, ug)
c = (ng / (ng - 1)) * ((n - 1) / (n - kx))
V = XtX_inv @ S @ XtX_inv * c
se = np.sqrt(np.diag(V))
tstat = beta / se
pval = 2 * stats.t.sf(np.abs(tstat), df=ng - 1)

print(f"N={n}, 公司数={ng}")
rows = []
for i, col in enumerate(ev_cols):
    k = -int(col[4:]) if col[3] == "m" else int(col[4:])
    rows.append((k, beta[i], se[i], pval[i]))
    print(f"k={k:+d}: beta={beta[i]:+.4f} se={se[i]:.4f} t={tstat[i]:+.2f} p={pval[i]:.3f}")

pd.DataFrame(rows, columns=["rel_time", "coef", "se", "p"]).to_csv(
    r"C:\Users\Zpphz\WorkBuddy\2026-11-27-17-18-08\analysis_output\event_study_results.csv",
    index=False, encoding="utf-8-sig")

# ---------- 画图（仿示例图样式） ----------
pts = [(k, b, s) for k, b, s, _ in rows] + [(-1, 0.0, 0.0)]
pts.sort()
ks = np.array([p[0] for p in pts]); coefs = np.array([p[1] for p in pts])
ci = 1.96 * np.array([p[2] for p in pts])

fig, ax = plt.subplots(figsize=(9, 5.6))
ax.axhline(0, color="#2b6a8f", lw=1.4, zorder=1)
ax.axvline(0, color="#555", lw=1.2, ls="--", zorder=1)
ax.errorbar(ks[ks < 0], coefs[ks < 0], yerr=ci[ks < 0], fmt="o-", ms=5,
            color="#2b6a8f", ecolor="#2b6a8f", elinewidth=1.2, capsize=3, zorder=3)
ax.errorbar(ks[ks >= 0], coefs[ks >= 0], yerr=ci[ks >= 0], fmt="o-", ms=5,
            color="#b03a2e", ecolor="#b03a2e", elinewidth=1.2, capsize=3, zorder=3)
ax.set_xlabel("政策前后（相对政策年份）", fontsize=12)
ax.set_ylabel("政策效应", fontsize=12)
ax.set_xticks(range(KMIN, KMAX + 1))
ax.set_title("图 1  跨境电商综试区上市公司 ROA 平行趋势检验", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = r"C:\Users\Zpphz\WorkBuddy\2026-11-27-17-18-08\analysis_output\图1_平行趋势检验.png"
fig.savefig(out, dpi=200)
print("SAVED", out)
