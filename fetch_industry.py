# -*- coding: utf-8 -*-
"""
Phase 6 / 阶段A：行业分类抓取（申万一级，AkShare 免费接口，无需 token）

数据源与实测结论（2026-10-21 探针验证）：
  - ak.sw_index_first_info()        -> 31 个申万一级行业（行业代码 形如 "801010.SI"）
  - ak.index_component_sw(symbol=)  -> 成分股；**symbol 必须去掉 ".SI" 后缀**（传 "801010"）
    实测传 "801010.SI" 会 KeyError。

产出：
  - data/industry.pkl               : 规范化映射表 [code, industry, industry_code, source]
  - data/stock_info.pkl             : 增加 industry / industry_code 列（改前先备份）
  - ../audit/phase6_industry_coverage.csv : 覆盖率报告（含退市股缺失统计）

关键限制（如实记录，不掩饰）：
  1. 申万成分股接口只覆盖**当前在市**股票；**退市股拿不到行业标签** -> 填 "未知"。
  2. 该接口给出的是**当前时点**的行业归属，不是历史时点；
     对历史回测属于「用当前标签近似历史标签」，会引入轻微前视，需在报告中标注。
"""
import os
import sys
import time
import shutil
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
AUDIT = os.path.join(os.path.dirname(BASE), "audit")

# ---- 代理绕过（与 fetch_fixed.py:31-44 一致）----
NOPROXY = {"http": None, "https": None}
_orig_request = requests.api.request


def _no_proxy(method, url, **kwargs):
    kwargs.setdefault("proxies", NOPROXY)
    return _orig_request(method, url, **kwargs)


requests.api.request = _no_proxy

import pandas as pd  # noqa: E402
import akshare as ak  # noqa: E402


def fetch_sw_level1_list(retries=3):
    """申万一级行业清单。返回 DataFrame[行业代码, 行业名称, 成份个数]"""
    last = None
    for i in range(retries):
        try:
            api = getattr(ak, "index_first_info_sw", None) or ak.sw_index_first_info
            df = api()
            if df is not None and len(df):
                return df
            last = "空返回"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"申万一级行业清单获取失败: {last}")


def fetch_constituents(sw_code, retries=3):
    """取单个申万一级行业成分股。sw_code 形如 "801010"（已去掉 .SI）。"""
    last = None
    for i in range(retries):
        try:
            df = ak.index_component_sw(symbol=sw_code)
            if df is not None and len(df) and "证券代码" in df.columns:
                return df
            last = f"返回异常 shape={None if df is None else df.shape}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.0 * (i + 1))
    print(f"    [WARN] 行业 {sw_code} 成分股获取失败: {last}")
    return None


def norm_code(x):
    """统一股票代码为 6 位纯数字。

    项目内部使用带市场前缀的 8 位代码（sh600000 / sz000001 / bj920000），
    AkShare 返回 6 位纯数字。两者以「末 6 位」对齐（避免猜前缀规则：
    9 开头在上海是 900xxx B股、在北京是 920xxx，按首位判断会错）。
    """
    s = str(x).strip()
    if "." in s:
        s = s.split(".")[0]
    s = s.lower()
    for p in ("sh", "sz", "bj"):
        if s.startswith(p):
            s = s[len(p):]
            break
    return s[-6:].zfill(6)


def code6_of_project(series):
    """把项目内部 8 位带前缀代码 -> 6 位纯数字"""
    return series.astype(str).str.strip().str[-6:].str.zfill(6)


def build_industry_map(verbose=True):
    """抓取并构建 申万一级 code->industry 映射"""
    sw = fetch_sw_level1_list()
    rows = []
    for i, r in sw.iterrows():
        code_raw = str(r["行业代码"])
        name = str(r["行业名称"])
        sw_code = code_raw.replace(".SI", "").strip()
        if verbose:
            print(f"  [{i+1}/{len(sw)}] {name}({sw_code}) ...", end="", flush=True)
        c = fetch_constituents(sw_code)
        if c is None:
            print(" 失败")
            continue
        codes = [norm_code(x) for x in c["证券代码"].tolist()]
        for cd in codes:
            rows.append({"code": cd, "industry": name, "industry_code": sw_code})
        if verbose:
            print(f" {len(codes)} 只")
        time.sleep(0.25)  # 温和限速，避免被限流

    if not rows:
        raise RuntimeError("未获取到任何行业成分股")

    m = pd.DataFrame(rows)
    dup = m[m.duplicated("code", keep=False)]
    if len(dup):
        # 同一只股票出现在多个申万一级行业：保留首次出现，并记录告警
        print(f"  [WARN] {dup['code'].nunique()} 只股票出现在多个申万一级行业，保留首次出现")
        m = m.drop_duplicates("code", keep="first")
    m["source"] = "akshare_sw_level1"
    return m.reset_index(drop=True)


def coverage_report(ind_map):
    """覆盖率报告：相对股票主表 + 相对行情长表（含退市）"""
    os.makedirs(AUDIT, exist_ok=True)
    si_path = os.path.join(DATA, "stock_info.pkl")
    daily_path = os.path.join(DATA, "daily.pkl")
    out = []

    if os.path.exists(si_path):
        si = pd.read_pickle(si_path)
        si_codes = set(code6_of_project(si["code"])) if "code" in si.columns else set()
        hit = len(si_codes & set(ind_map["code"]))
        out.append({"范围": "stock_info.pkl 股票主表", "股票数": len(si_codes),
                    "有行业标签": hit, "覆盖率": round(hit / len(si_codes), 4) if si_codes else None})
        if "delist_date" in si.columns:
            dl = si[si["delist_date"].notna()]
            dlc = set(code6_of_project(dl["code"]))
            dh = len(dlc & set(ind_map["code"]))
            out.append({"范围": "其中已退市股", "股票数": len(dlc), "有行业标签": dh,
                        "覆盖率": round(dh / len(dlc), 4) if len(dlc) else None})
            alive = si_codes - dlc
            ah = len(alive & set(ind_map["code"]))
            out.append({"范围": "其中在市股", "股票数": len(alive), "有行业标签": ah,
                        "覆盖率": round(ah / len(alive), 4) if alive else None})

    if os.path.exists(daily_path):
        try:
            d = pd.read_pickle(daily_path)
            if "code" in d.columns:
                dc = set(code6_of_project(d["code"]).unique())
                dh = len(dc & set(ind_map["code"]))
                out.append({"范围": "daily.pkl 行情长表(含退市)", "股票数": len(dc),
                            "有行业标签": dh, "覆盖率": round(dh / len(dc), 4) if dc else None})
        except Exception as e:
            print(f"  [WARN] daily.pkl 读取失败(跳过): {type(e).__name__}")

    df = pd.DataFrame(out)
    p = os.path.join(AUDIT, "phase6_industry_coverage.csv")
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"  覆盖率报告 -> {p}")
    if len(df):
        print(df.to_string(index=False))
    return df


def main():
    print("=" * 66)
    print("Phase 6 / 阶段A：抓取申万一级行业分类（AkShare，免 token）")
    print("=" * 66)
    t0 = time.time()
    ind = build_industry_map()
    print(f"\n共获取 {len(ind)} 条映射，{ind['industry'].nunique()} 个行业，"
          f"耗时 {time.time()-t0:.1f}s")

    os.makedirs(DATA, exist_ok=True)
    ip = os.path.join(DATA, "industry.pkl")
    ind.to_pickle(ip)
    print(f"行业映射 -> {ip}")

    # ---- 合并进 stock_info.pkl（先备份，保证可逆）----
    si_path = os.path.join(DATA, "stock_info.pkl")
    if not os.path.exists(si_path):
        universe = pd.read_pickle(os.path.join(DATA, "universe.pkl"))
        si = universe[["symbol", "name"]].rename(columns={"symbol":"code"}).copy()
        si["limit_pct"] = si.code.map(lambda c: .30 if c.startswith("bj") else
                                      .20 if c.startswith(("sh688", "sz30")) else .10)
        si.loc[si.name.str.contains("ST", na=False) & si.limit_pct.eq(.10), "limit_pct"] = .05
        si.to_pickle(si_path)
    if os.path.exists(si_path):
        bak = si_path + ".phase6_bak"
        if not os.path.exists(bak):
            shutil.copy2(si_path, bak)
            print(f"已备份原 stock_info.pkl -> {os.path.basename(bak)}")
        si = pd.read_pickle(si_path)
        # 项目代码为 8 位带前缀（sh/sz/bj），以末 6 位与行业映射对齐
        si["_code6"] = code6_of_project(si["code"])
        m = ind.set_index("code")
        si["industry"] = si["_code6"].map(m["industry"]).fillna("未知")
        si["industry_code"] = si["_code6"].map(m["industry_code"]).fillna("")
        si = si.drop(columns=["_code6"])
        si.to_pickle(si_path)
        n_unk = int((si["industry"] == "未知").sum())
        print(f"stock_info.pkl 已增加 industry/industry_code 列；"
              f"其中 '未知' = {n_unk} / {len(si)} ({n_unk/len(si):.1%})")
    else:
        print(f"[WARN] 未找到 {si_path}，跳过合并")

    print()
    coverage_report(ind)
    print("\n完成。")


if __name__ == "__main__":
    main()
