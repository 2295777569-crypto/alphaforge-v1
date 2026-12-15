# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 2: 因子层
------------------------------------------------------------
25 个因子，全部向量化，严格满足 point-in-time（T 日收盘后可得）。
输出：dict[name] = DataFrame(index=交易日, columns=股票代码, values=因子值)

因子分类与幻方式的"多源"思路对齐：
  动量/反转  → 捕捉趋势惯性 + 短期过度反应
  波动/风险  → 低波异象、特质风险溢价
  量价/流动  → 换手、量能、Amihud 非流动性
  位置/形态  → 均线偏离、RSI、布林、ATR

前视偏差标记 pit_safe：
  True  = 只用 T 日及之前的价量数据，可进回测
  False = 用当前时点截面（PE/PB），只允许用于"今日选股"，进回测会作弊
"""
import numpy as np
import pandas as pd

EPS = 1e-12
ANN = np.sqrt(252)

# name -> (方向, 是否可回测, 中文名, 归类)
FACTOR_META = {
    "mom_5":      ( 1, True,  "5日动量",        "动量反转"),
    "mom_20":     ( 1, True,  "20日动量",       "动量反转"),
    "mom_60":     ( 1, True,  "60日动量",       "动量反转"),
    "mom_120":    ( 1, True,  "120日动量",      "动量反转"),
    "mom_skip5":  ( 1, True,  "20日剔除近5日动量","动量反转"),
    "rev_1":      ( 1, True,  "1日反转",        "动量反转"),
    "rev_5":      ( 1, True,  "5日反转",        "动量反转"),
    "high_pos":   ( 1, True,  "距52周高点",     "动量反转"),
    "vol_20":     ( 1, True,  "20日波动率",     "波动风险"),
    "vol_60":     ( 1, True,  "60日波动率",     "波动风险"),
    "dvol_20":    ( 1, True,  "20日下行波动",   "波动风险"),
    "maxdd_60":   ( 1, True,  "60日最大回撤",   "波动风险"),
    "skew_60":    ( 1, True,  "60日收益偏度",   "波动风险"),
    "beta_120":   ( 1, True,  "120日Beta",      "波动风险"),
    "turn_5":     ( 1, True,  "5日平均换手",    "量价流动"),
    "turn_z":     ( 1, True,  "换手率异常度",   "量价流动"),
    "amt_ratio":  ( 1, True,  "量比(5/20)",     "量价流动"),
    "illiq_20":   ( 1, True,  "Amihud非流动性", "量价流动"),
    "pv_corr_20": ( 1, True,  "量价相关性",     "量价流动"),
    "ma_gap_20":  ( 1, True,  "MA20偏离",       "位置形态"),
    "ma_gap_60":  ( 1, True,  "MA60偏离",       "位置形态"),
    "rsi_14":     ( 1, True,  "RSI14",          "位置形态"),
    "boll_pos":   ( 1, True,  "布林位置",       "位置形态"),
    "atr_norm":   ( 1, True,  "ATR占价比",      "位置形态"),
    "size":       ( 1, False, "log总市值",      "基本面"),
    "ep":         ( 1, False, "盈利收益率1/PE",  "基本面"),
    "bp":         ( 1, False, "账面市值比1/PB",  "基本面"),
    # ---- v2 扩充：把因子库从"仅日收益"扩展到"开盘/日内/资金流/趋势质量" ----
    "gap_20":      ( 1, True,  "隔夜跳空(20日)",   "日内结构"),
    "intraday_20": ( 1, True,  "日内收益(20日)",   "日内结构"),
    "amp_ratio":   ( 1, True,  "振幅比(20/60)",    "日内结构"),
    "eff_20":      ( 1, True,  "Kaufman效率比",   "趋势质量"),
    "vwap_dev":    ( 1, True,  "收盘价VWAP偏离",  "趋势质量"),
    "obv_slope":   ( 1, True,  "OBV资金流斜率",   "趋势质量"),
    "vol_trend":   ( 1, True,  "量能趋势(5/60)",  "量价流动"),
    "vol_term":    ( 1, True,  "波动率期限比",    "波动风险"),
    "idio_vol":    ( 1, True,  "特质波动(去Beta)", "波动风险"),
    "mom_acc":     ( 1, True,  "动量加速度",      "动量反转"),
    "up_ratio_20": ( 1, True,  "上涨天数占比",    "动量反转"),
    "sharpe_60":   ( 1, True,  "60日夏普",        "趋势质量"),
}

DIRECTION = {k: v[0] for k, v in FACTOR_META.items()}
PIT_SAFE = {k: v[1] for k, v in FACTOR_META.items()}


def _wide(daily):
    d = daily.sort_values(["date", "code"])
    out = {}
    for f in ["open", "high", "low", "close", "volume"]:
        out[f] = d.pivot(index="date", columns="code", values=f).astype("float32")
    out["amount"] = (out["volume"] * out["close"]).astype("float32")
    return out


def _rsi(close, n=14):
    diff = close.diff()
    up = diff.clip(lower=0).rolling(n).mean()
    dn = (-diff.clip(upper=0)).rolling(n).mean()
    rs = up / (dn + EPS)
    return 100 - 100 / (1 + rs)


def _maxdd(close, n):
    roll_max = close.rolling(n, min_periods=n // 2).max()
    return (close / (roll_max + EPS) - 1).abs()


def build(daily, uni, bench_close=None, members=None):
    """返回 dict[factor] -> DataFrame(date x code)，全部 float32"""
    w = _wide(daily)
    close, high, low, vol, amt = w["close"], w["high"], w["low"], w["volume"], w["amount"]
    ret = close.pct_change(fill_method=None)
    # 除权跳空污染：单日收益截断在 ±21%（防数据源复权异常把因子带偏）
    ret = ret.clip(-0.21, 0.21)

    # 流通股本近似：当前流通市值 / 当前价（假设股本期内不变）
    fs = {}
    if uni is not None and len(uni):
        u = uni.set_index("symbol")
        shares = (u["nmc"] / u["trade"].replace(0, np.nan))
        fs = shares.reindex(close.columns)
    if isinstance(fs, pd.Series) and fs.notna().sum() > 0:
        turn = vol.div(fs.astype("float32"), axis=1) * 100.0   # %
    else:
        turn = vol / vol.rolling(60, min_periods=20).mean()

    F = {}
    # ---------------- 动量 / 反转 ----------------
    for n in (5, 20, 60, 120):
        F[f"mom_{n}"] = (close / close.shift(n) - 1)
    F["mom_skip5"] = (close.shift(5) / close.shift(25) - 1)
    F["rev_1"] = -ret
    F["rev_5"] = -(close / close.shift(5) - 1)
    F["high_pos"] = close / close.rolling(250, min_periods=120).max()

    # ---------------- 波动 / 风险 ----------------
    F["vol_20"] = ret.rolling(20).std() * ANN
    F["vol_60"] = ret.rolling(60).std() * ANN
    F["dvol_20"] = ret.clip(upper=0).rolling(20).std() * ANN * -1
    F["maxdd_60"] = -_maxdd(close, 60)
    F["skew_60"] = ret.rolling(60).skew()
    if bench_close is not None and len(bench_close) > 30:
        b = bench_close.reindex(close.index).pct_change(fill_method=None).clip(-0.21, 0.21)
        cov = ret.rolling(120).cov(b)
        var = b.rolling(120).var()
        beta = cov.div(var + EPS, axis=0)
        F["beta_120"] = -beta.abs()
    else:
        F["beta_120"] = pd.DataFrame(np.nan, index=close.index, columns=close.columns)

    # ---------------- 量价 / 流动性 ----------------
    F["turn_5"] = -turn.rolling(5).mean()
    F["turn_z"] = -((turn - turn.rolling(60, min_periods=30).mean()) /
                    (turn.rolling(60, min_periods=30).std() + EPS))
    F["amt_ratio"] = amt.rolling(5).mean() / (amt.rolling(20).mean() + EPS)
    F["illiq_20"] = (ret.abs() / (amt + EPS)).rolling(20).mean() * 1e9
    F["pv_corr_20"] = -ret.rolling(20).corr(vol.pct_change(fill_method=None))

    # ---------------- 位置 / 形态 ----------------
    ma20, ma60 = close.rolling(20).mean(), close.rolling(60).mean()
    F["ma_gap_20"] = close / (ma20 + EPS) - 1
    F["ma_gap_60"] = close / (ma60 + EPS) - 1
    F["rsi_14"] = -( _rsi(close, 14) - 50 ).abs()      # 极端超买/超卖都扣分
    sd20 = close.rolling(20).std()
    F["boll_pos"] = -((close - ma20) / (2 * sd20 + EPS)).abs()
    tr = pd.DataFrame(
        np.fmax(np.fmax((high - low).values,
                        (high - close.shift()).abs().values),
                (low - close.shift()).abs().values),
        index=close.index, columns=close.columns).astype("float32")
    F["atr_norm"] = -(tr.rolling(14).mean() / (close + EPS))

    # ---------------- v2 扩充：日内结构 / 趋势质量 / 资金流 ----------------
    op = w["open"]
    # 隔夜跳空（高开缺口在 A 股多为情绪透支，取负）
    gap = (op / close.shift(1) - 1).clip(-0.21, 0.21)
    F["gap_20"] = -gap.rolling(20, min_periods=10).mean()
    # 日内收益（收盘 vs 开盘），正向为日内走强，取负=偏好日内被砸的票
    intraday = (close - op) / (op + EPS)
    F["intraday_20"] = -intraday.rolling(20, min_periods=10).mean()
    # 振幅比：短期振幅 / 长期振幅，放大说明分歧加剧
    amp = (high - low) / (close + EPS)
    F["amp_ratio"] = -(amp.rolling(20, min_periods=10).mean() /
                       (amp.rolling(60, min_periods=30).mean() + EPS))
    # Kaufman 效率比：净位移 / 总路程，越高说明走势越"干净"
    F["eff_20"] = (close - close.shift(20)).abs() / (ret.abs().rolling(20, min_periods=10).sum() + EPS)
    # 收盘价相对 VWAP 的偏离：持续收在均价下方说明有抛压
    vwap = amt / (vol + EPS)
    F["vwap_dev"] = -((close - vwap) / (vwap + EPS)).rolling(20, min_periods=10).mean()
    # OBV 资金流斜率（标准化）
    obv = (np.sign(ret).fillna(0) * vol).cumsum()
    F["obv_slope"] = (obv - obv.shift(20)) / (obv.abs().rolling(60, min_periods=30).mean() + EPS)
    # 量能趋势：缩量（相对长期）在均值回归框架里是利好
    F["vol_trend"] = -(vol.rolling(5).mean() / (vol.rolling(60, min_periods=30).mean() + EPS))
    # 波动率期限结构：短波动 / 长波动，>1 表示波动正在放大
    F["vol_term"] = -(ret.rolling(20, min_periods=10).std() /
                      (ret.rolling(60, min_periods=30).std() + EPS))
    # 特质波动：剔除市场共同波动后的残差波动（低特质波动溢价）
    mkt = (ret if members is None else ret.where(members)).mean(axis=1)
    F["idio_vol"] = -(ret.sub(mkt, axis=0)).rolling(60, min_periods=30).std() * ANN
    # 动量加速度：本月动量 减 上月动量
    F["mom_acc"] = (close / close.shift(20) - 1) - (close.shift(20) / close.shift(40) - 1)
    # 上涨天数占比（短期反转：连涨后回落概率大）
    F["up_ratio_20"] = -(ret.gt(0).astype("float32").rolling(20, min_periods=10).mean())
    # 60 日夏普：风险调整后的动量
    F["sharpe_60"] = (close / close.shift(60) - 1) / (ret.rolling(60, min_periods=30).std() * ANN + EPS)

    # ---------------- 基本面（非 PIT，仅今日选股可用）----------------
    if uni is not None and len(uni):
        u = uni.set_index("symbol")
        pe = u["per"].replace(0, np.nan)
        pb = u["pb"].replace(0, np.nan)
        size_s = np.log(u["mktcap"].clip(lower=1e6))
        ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
        F["size"] = ones.mul(-size_s.reindex(close.columns).astype("float32"), axis=1)
        F["ep"] = ones.mul((1.0 / pe).clip(-0.5, 0.5).reindex(close.columns).astype("float32"), axis=1)
        F["bp"] = ones.mul((1.0 / pb).clip(0, 5).reindex(close.columns).astype("float32"), axis=1)
    else:
        for k in ("size", "ep", "bp"):
            F[k] = pd.DataFrame(np.nan, index=close.index, columns=close.columns)

    return {k: v.astype("float32") for k, v in F.items()}


# ------------------------------------------------------------------ 处理管线
def _mad_winsor(a, n_mad=5.0):
    med = np.nanmedian(a, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(a - med), axis=1, keepdims=True)
    lo = med - n_mad * 1.4826 * mad
    hi = med + n_mad * 1.4826 * mad
    return np.clip(a, lo, hi)


def _row_z(a):
    with np.errstate(invalid="ignore"):
        m = np.nanmean(a, axis=1, keepdims=True)
        s = np.nanstd(a, axis=1, keepdims=True)
    return (a - m) / (s + EPS)


def winsorize_zscore(df, n_mad=5.0):
    """横截面 MAD 去极值 + Z-score（对分布偏度稳健）"""
    a = np.asarray(df.values, dtype=np.float32)
    return pd.DataFrame(_row_z(_mad_winsor(a, n_mad)), index=df.index, columns=df.columns)


def _bucket(df, n):
    a = np.asarray(df.values, dtype=np.float32)
    r = np.empty(a.shape, dtype=np.float32)
    nan_mask = ~np.isfinite(a)
    a2 = np.where(nan_mask, np.inf, a)          # NaN 排最后
    order = a2.argsort(axis=1)
    r[np.arange(a.shape[0])[:, None], order] = np.arange(a.shape[1], dtype=np.float32)
    r[nan_mask] = np.nan
    nv = np.isfinite(r).sum(axis=1, keepdims=True)
    b = np.ceil(r / np.maximum(nv, 1) * n)
    return np.clip(b, 1, n)


# 被视为「无行业标签」的取值：不参与行业中性，回退全市场 Z
_NO_INDUSTRY = {"未知", "", "nan", "none", "None", "NaN"}


def _industry_group_ids(labels):
    """把行业标签（长度=n_cols 的 Series/数组）转为数值分组 id；无标签者为 NaN。"""
    s = pd.Series(labels).astype(str).str.strip()
    s = s.where(~s.isin(_NO_INDUSTRY), other=np.nan)
    codes = pd.Categorical(s).codes                    # NaN -> -1
    return np.where(codes >= 0, codes.astype(float), np.nan)


def neutralize_by_industry(df, industry_df, min_group=8):
    """【因子层】按申万一级行业分组，组内做去极值 + Z-score。

    ⚠️ 重要：这是**因子层**中性化，**不等价于组合层行业中性**。已知三个局限，
       不得因本函数执行过就认定最终组合已行业中性：

       1) **行业样本过少**：组内有效样本 < min_group 时回退全市场 Z，
          该行业实际未被中性化（回退情况记入诊断）。
       2) **行业标签缺失**：标签为 NaN / "未知" / 空 的股票不参与行业中性，
          同样回退全市场 Z。当前申万成分股接口不覆盖退市股，退市股即属此类。
       3) **权重再分配会重新引入偏离**：后续组合层的波动平价加权、单票封顶、
          行业封顶与回补会重新分配权重，可能把此处已消除的行业偏离重新带回。
          **组合层必须单独施加行业权重约束，并单独检验。**

    另注：本函数使用**当前时点**的行业标签近似历史标签（申万成分股接口只提供
    当前归属），对历史回测属轻微前视，已在 Phase 6 报告中标注。

    :param df:          因子原始值 DataFrame (index=date, columns=code)
    :param industry_df: code -> 行业标签 的 Series/dict（静态标签；时变 DataFrame 暂不支持）
    :param min_group:   组内有效样本下限，不足则回退全市场 Z
    """
    a = np.asarray(df.values, dtype=np.float32)
    z_all = _row_z(_mad_winsor(a))

    if industry_df is None:
        return pd.DataFrame(z_all, index=df.index, columns=df.columns)
    if isinstance(industry_df, pd.DataFrame):
        raise NotImplementedError("时变行业标签（DataFrame）暂不支持，请传 code->行业 的 Series/dict")

    gid = _industry_group_ids(pd.Series(industry_df).reindex(df.columns))
    if not np.isfinite(gid).any():
        return pd.DataFrame(z_all, index=df.index, columns=df.columns)

    out = np.full_like(a, np.nan)
    diag = {"n_group": int(np.unique(gid[np.isfinite(gid)]).size),
            "small_group": 0, "no_label": int((~np.isfinite(gid)).sum())}
    with np.errstate(invalid="ignore"):
        for g in np.unique(gid[np.isfinite(gid)]):
            col_mask = (gid == g)
            mask = np.broadcast_to(col_mask, a.shape)
            cnt = int(col_mask.sum())
            if cnt < min_group:
                diag["small_group"] += 1
                continue
            sub = np.where(mask, z_all, np.nan)
            m = np.nanmean(sub, axis=1, keepdims=True)
            s = np.nanstd(sub, axis=1, keepdims=True)
            zz = (sub - m) / (s + EPS)
            ok = mask & np.isfinite(zz)
            out = np.where(ok, zz, out)
    out = np.where(np.isfinite(out), out, z_all)
    res = pd.DataFrame(out, index=df.index, columns=df.columns)
    res.attrs["neutralize_diag"] = diag
    return res


def neutralize(df, size_df, vol_df, n_size=5, n_vol=5, industry_df=None, min_group=8):
    """中性化入口。

    industry_df 为 None（默认）时：按「市值 × 波动」分组，组内 Z-score（历史行为，
    全市场行业标签不可得时的工程折中）。
    industry_df 传入 code->行业 映射时：走**申万一级行业**分组（见
    neutralize_by_industry 的三个局限说明——仍属因子层，非组合层中性）。
    """
    if industry_df is not None:
        return neutralize_by_industry(df, industry_df, min_group=min_group)
    a = np.asarray(df.values, dtype=np.float32)
    z_all = _row_z(_mad_winsor(a))
    if n_size <= 1 and n_vol <= 1:
        return pd.DataFrame(z_all, index=df.index, columns=df.columns)

    sz = _bucket(size_df, n_size)
    vl = _bucket(vol_df, n_vol)
    grp = np.where(np.isfinite(sz) & np.isfinite(vl), sz * 100 + vl, np.nan)

    out = np.full_like(a, np.nan)
    with np.errstate(invalid="ignore"):
        for g in np.unique(grp[np.isfinite(grp)]):
            mask = (grp == g)
            if mask.sum() < 8:
                continue
            sub = np.where(mask, z_all, np.nan)
            cnt = mask.sum(axis=1)
            m = np.nanmean(sub, axis=1, keepdims=True)
            s = np.nanstd(sub, axis=1, keepdims=True)
            zz = (sub - m) / (s + EPS)
            ok = mask & (cnt[:, None] >= 8)
            out = np.where(ok, zz, out)
    out = np.where(np.isfinite(out), out, z_all)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def forward_returns(close, periods):
    """前向收益：T 日因子 → T+1 建仓 → T+1+N 卖出，严格无前视"""
    out = {}
    for n in periods:
        fwd = close.shift(-(n + 1)) / close.shift(-1) - 1
        out[n] = fwd
    return out
