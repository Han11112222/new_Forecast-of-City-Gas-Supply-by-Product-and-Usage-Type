# -*- coding: utf-8 -*-
"""
도시가스 공급량 중장기 추정 (2036 ~ 2045)

- 저장소의 '2045중장기사업계획.xlsx'(2035년까지 작성)를 읽어 2036~2045를 추세 모델로 채움
- 모든 모델은 '데이터에서 계수를 추정'하는 방식 (임의의 감쇠/고정값 없음)
- 모델 6종 중 선택, 용도별로 다른 모델 지정 가능, 모델별 결과/검증오차 비교
- 원본 서식·수식을 유지한 엑셀로 다운로드
"""
import io
import os
import re
from copy import copy

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from openpyxl import load_workbook
from openpyxl.formula.translate import Translator
from openpyxl.utils import get_column_letter

st.set_page_config(page_title="공급량 중장기 추정", layout="wide")

TARGET_END = 2045
PLAN_END = 2035  # 원래 계획이 작성된 마지막 해
# 확정값 (2026~2029년, 사용자가 확인한 엑셀 값). 저장소 엑셀이 예전 값이면 이 값으로 교체해 사용합니다.
CONFIRMED_VALUES = {
    "주택용_취사/개별난방": {2026: 24689242, 2027: 24762440, 2028: 25114005, 2029: 24944797},
    "주택용_중집난방": {2026: 836497, 2027: 835248, 2028: 843196, 2029: 834350},
    "업무난방": {2026: 693593, 2027: 684270, 2028: 677113, 2029: 670119},
    "일반용": {2026: 3381184, 2027: 3351860, 2028: 3342768, 2029: 3303216},
    "냉난방용": {2026: 1403814, 2027: 1399607, 2028: 1442951, 2029: 1424315},
    "산업용": {2026: 8678288, 2027: 8727394, 2028: 8718795, 2029: 8592138},
    "열병합용": {2026: 248368, 2027: 248970, 2028: 278738, 2029: 249837},
    "연료전지용": {2026: 203147, 2027: 591953, 2028: 862788, 2029: 867490},
    "수송용(BIO포함)": {2026: 3174626, 2027: 2973354, 2028: 2511844, 2029: 2155094},
    "주한미군용": {2026: 57073, 2027: 56144, 2028: 54682, 2029: 53338},
}

HH_TITLE_H = 84  # 오른쪽 표 머리글을 왼쪽 표 머리글 높이에 맞추는 제목 영역 높이(px)
GSHEET_ID = "1gIhArPlLBJ9fwlaqXtZWxiKlSK9hbRuz6HcDw_Yf7Is"  # 월별 상품별 공급량 구글 시트 (취사용·개별난방용 행 사용)
PLOT_CFG = {"scrollZoom": True, "displaylogo": False}  # 마우스 휠 확대/축소


def _merge_over(over, conf_over):
    """가정용 시뮬레이션 대체값 + 확정값 교체분을 행별 Series로 합침"""
    out = {r: s.copy() for r, s in over.items()}
    for r, d in conf_over.items():
        cs = pd.Series(d, dtype=float)
        out[r] = pd.concat([cs, out[r]]) if r in out else cs
    return out


def show_chart(fig):
    """휠 확대 + 드래그 = 화면 이동(pan)"""
    fig.update_layout(dragmode="pan")
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)

REPO_PLAN_FILE = "2045중장기사업계획.xlsx"
YEAR_RE = re.compile(r"^\s*(\d{4})\s*년?\s*$")
TOTAL_LABELS = {"합계", "총합계", "총계"}
FOLLOW_GLOBAL = "(전체 모델 따름)"

# ─────────────────────────────────────────────────────────
# 1. 추세 모델 (모두 데이터로 계수를 추정)
# ─────────────────────────────────────────────────────────
MODELS = {
    "1. 선형 회귀": "linear",
    "2. 2차 곡선": "quad",
    "3. 로그 추세": "log",
    "4. 지수 추세": "exp",
    "5. 연평균 성장률(CAGR)": "cagr",
    "6. Holt 지수평활": "holt",
}
MODEL_NAME = {v: k for k, v in MODELS.items()}
MODEL_NAME.update({"hh": "가정용 기온 시뮬레이션", "hold": "임시 유지 (담당부서 자료 대기)"})
MODEL_DESC = {
    "linear": "**y = a + b·t** 직선을 최소제곱법으로 적합해 연장합니다. 매년 **일정한 양**씩 증가/감소하는 흐름에 맞고, 설명이 가장 쉽습니다.",
    "quad": "**y = a + b·t + c·t²** 곡선을 적합합니다. 증감폭이 점점 **커지거나 작아지는(가속·둔화)** 흐름을 반영합니다. 다만 10년 외삽 시 방향이 꺾일 수 있어 주의가 필요합니다.",
    "log": "**y = a + b·ln(t)** 를 적합합니다. 초기에 크게 변하고 이후 변화폭이 줄어드는 **성숙·포화형** 패턴에 맞습니다. 증가/감소 방향은 바뀌지 않습니다.",
    "exp": "**ln(y) = a + b·t** 를 회귀합니다. 매년 **일정한 비율(복리)** 로 변하는 흐름에 맞고, 값이 항상 양수입니다.",
    "cagr": "학습 기간 **첫해와 마지막해**로 구한 연평균 증감률을 매년 적용합니다. 가장 단순하지만 양 끝 값에 민감합니다.",
    "holt": "수준(level)과 추세(trend)를 **최근 값에 더 가중**해 갱신하는 지수평활입니다. 평활계수는 오차가 최소가 되도록 **데이터에서 자동 추정**되며, 최근 흐름에 민감합니다.",
}


def _holt(y):
    """Holt 선형 지수평활: alpha/beta를 격자탐색으로 추정(1단계 예측오차 SSE 최소)"""
    best = None
    grid = np.arange(0.05, 1.0, 0.05)
    for a in grid:
        for b in grid:
            lv, tr, sse = y[0], y[1] - y[0], 0.0
            for v in y[1:]:
                pred = lv + tr
                sse += (v - pred) ** 2
                new_lv = a * v + (1 - a) * pred
                tr = b * (new_lv - lv) + (1 - b) * tr
                lv = new_lv
            if best is None or sse < best[0]:
                best = (sse, lv, tr, a, b)
    return best


def adjust_path(last, out, mult=1.0, phi=1.0):
    """[추가 옵션] 모델이 추정한 경로의 '연간 증감폭'을 사용자가 조정
       mult : 기울기 배율 (1.0 = 모델 그대로, 0.5 = 증감폭 절반)
       phi  : 감쇠계수 (k년째 증감폭에 phi**k 적용, 1.0 = 적용 안 함)"""
    if mult == 1.0 and phi == 1.0:
        return out
    path = np.concatenate([[last], out])
    d = np.diff(path) * mult * phi ** np.arange(1, len(out) + 1)
    return last + np.cumsum(d)


def project(years, vals, n, model, train_start=None, anchor=True, mult=1.0, phi=1.0, rate_pct=None):
    """
    years/vals : 실적·계획 연도와 값 (NaN 허용)
    n          : 이후 몇 년을 예측할지
    anchor     : True면 마지막 해 값에서 끊김 없이 이어지도록 모델선을 평행이동
    mult/phi   : [추가 옵션] 기울기 배율 / 감쇠계수 (기본값이면 모델 결과 그대로)
    rate_pct   : [추가 옵션] 값이 있으면 모델 대신 '마지막 값 × (1+증감률)^t' 사용
    반환 : (예측값 ndarray 또는 None, 비고 문자열 또는 None)
    """
    years = np.asarray(years, float)
    vals = np.asarray(vals, float)
    ok = ~np.isnan(vals)
    if train_start is not None:
        ok &= years >= train_start
    if ok.sum() == 0:
        return None, None
    yr, y = years[ok], vals[ok]
    last = y[-1]
    k = np.arange(1, n + 1)
    note = None

    # 학습 점이 부족하면 선형으로 대체
    need = {"linear": 2, "quad": 3, "log": 2, "exp": 2, "cagr": 2, "holt": 4}[model]
    use = model
    if len(y) < need:
        if len(y) >= 2:
            use, note = "linear", f"학습 점 {len(y)}개로 부족해 선형으로 대체"
        else:
            return np.full(n, last), "학습 점 1개: 마지막 값 유지"
    if use == "exp" and (y <= 0).any():
        use, note = "linear", "0 이하 값이 있어 지수 추세 불가 → 선형으로 대체"

    t = yr - yr[0]
    tn = (yr[-1] + k) - yr[0]

    if use == "cagr":
        span = yr[-1] - yr[0]
        if y[0] > 0 and last > 0 and span > 0:
            r = (last / y[0]) ** (1 / span) - 1
        else:
            r, note = 0.0, "시작/끝 값이 0 이하라 증감률 0 적용"
        out = last * (1 + r) ** k
    elif use == "holt":
        _, lv, tr, _, _ = _holt(y)
        out = lv + tr * k
        if anchor:
            out = out + (last - (lv + tr * 0))  # 마지막 실적과 평활 수준의 차이만큼 이동
    else:
        if use == "linear":
            c = np.polyfit(t, y, 1); f = lambda x: np.polyval(c, x)
        elif use == "quad":
            c = np.polyfit(t, y, 2); f = lambda x: np.polyval(c, x)
        elif use == "log":
            c = np.polyfit(np.log(t + 1), y, 1); f = lambda x: np.polyval(c, np.log(x + 1))
        else:  # exp
            c = np.polyfit(t, np.log(y), 1); f = lambda x: np.exp(np.polyval(c, x))
        out = f(tn)
        if anchor:
            out = out + (last - f(t[-1]))
    if rate_pct is not None and not (isinstance(rate_pct, float) and np.isnan(rate_pct)):
        out = last * (1 + float(rate_pct) / 100.0) ** k
        note = f"직접 증감률 {float(rate_pct):+.2f}%/년 적용"
    else:
        out = adjust_path(last, out, mult, phi)
    return np.maximum(0, out), note


def backtest_mape(years, vals, model, train_start, anchor, holdout=3):
    """마지막 3개 연도를 가리고 예측했을 때의 평균 오차율(검증용). 점이 부족하면 NaN"""
    years = np.asarray(years, float)
    vals = np.asarray(vals, float)
    ok = ~np.isnan(vals) & (years >= train_start)
    yr, y = years[ok], vals[ok]
    if len(y) < holdout + 4:
        return np.nan
    pred, _ = project(yr[:-holdout], y[:-holdout], holdout, model, None, anchor)
    if pred is None:
        return np.nan
    test = y[-holdout:]
    return float(np.mean(np.abs(pred - test) / np.maximum(np.abs(test), 1e-9)))


def build_projection(layout, global_model, train_start, anchor, row_model,
                     mult=1.0, phi=1.0, row_mult=None, row_rate=None):
    """반환: (예측 DataFrame[엑셀행 x 연도], 적용모델 dict, 비고 dict)
       mult/phi/row_mult/row_rate 는 [추가 옵션]. 기본값이면 모델 추정 결과 그대로."""
    row_mult, row_rate = row_mult or {}, row_rate or {}
    hist, base_end = layout["hist"], layout["base_end"]
    hy = [y for y in hist.columns if y <= base_end]
    fut = list(range(base_end + 1, TARGET_END + 1))
    rows, used, notes = {}, {}, {}
    for r in layout["data_rows"]:
        m = row_model.get(r) or global_model
        rm = row_mult.get(r)
        p, nt = project(hy, hist.loc[r, hy].values.astype(float), len(fut), m, train_start, anchor,
                        mult=(rm / 100.0 if rm is not None else mult), phi=phi, rate_pct=row_rate.get(r))
        if p is not None:
            rows[r], used[r] = p, m
            if nt:
                notes[r] = nt
    return pd.DataFrame(rows, index=fut).T, used, notes


# ─────────────────────────────────────────────────────────
# 2. 엑셀 구조 인식 / 쓰기
# ─────────────────────────────────────────────────────────
def _norm(s):
    return re.sub(r"\s+", "", str(s)) if s is not None else ""


def _find_header(ws):
    best = None
    for r in range(1, min(ws.max_row, 40) + 1):
        cols = {}
        for c in range(1, ws.max_column + 1):
            v = ws.cell(r, c).value
            if v is None:
                continue
            m = YEAR_RE.match(str(v))
            if m:
                cols[int(m.group(1))] = c
        if len(cols) >= 5 and (best is None or len(cols) > len(best[1])):
            best = (r, cols)
    return best


def parse_layout(ws, ws_v):
    h = _find_header(ws)
    if not h:
        return None
    header_row, ycols = h
    first_col = min(ycols.values())
    label_col = None
    for c in range(first_col - 1, 0, -1):
        n = sum(isinstance(ws.cell(r, c).value, str) and ws.cell(r, c).value.strip() != ""
                for r in range(header_row + 1, header_row + 16))
        if n >= 3:
            label_col = c
            break
    if label_col is None:
        return None
    total_row, data_rows = None, []
    for r in range(header_row + 1, ws.max_row + 1):
        lab = ws.cell(r, label_col).value
        if lab is None or str(lab).strip() == "":
            continue
        if _norm(lab) in TOTAL_LABELS:
            total_row = r
            break
        data_rows.append(r)
    if total_row is None or not data_rows:
        return None
    years = sorted(ycols)

    def num(r, c):
        v = ws_v.cell(r, c).value
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan

    labels = {r: str(ws.cell(r, label_col).value).strip() for r in data_rows}
    hist = pd.DataFrame({r: [num(r, ycols[y]) for y in years] for r in data_rows}, index=years).T
    filled = [y for y in years if hist[y].notna().any()]
    if not filled:
        return None
    return dict(header_row=header_row, ycols=ycols, label_col=label_col, labels=labels,
                data_rows=data_rows, total_row=total_row, hist=hist, base_end=max(filled))


def write_workbook(file_bytes, sheet_name, layout, proj, used, global_model, train_start, anchor, extra=None):
    wb = load_workbook(io.BytesIO(file_bytes))
    ws = wb[sheet_name]
    ycols = dict(layout["ycols"])
    base_end = layout["base_end"]
    src_col = ycols[base_end]
    hr, tr = layout["header_row"], layout["total_row"]
    fut = list(proj.columns)

    src_hdr = ws.cell(hr, src_col)
    for y in fut:
        if y in ycols:
            continue
        new_c = max(ycols.values()) + 1
        ycols[y] = new_c
        h = ws.cell(hr, new_c)
        h._style = copy(src_hdr._style)
        h.value = f"{y}년" if isinstance(src_hdr.value, str) and "년" in src_hdr.value else y
    for y in fut:
        w = ws.column_dimensions[get_column_letter(src_col)].width
        if w:
            ws.column_dimensions[get_column_letter(ycols[y])].width = w

    def style_from_src(cell, src):
        if not cell.has_style:
            cell._style = copy(src._style)
        cell.number_format = src.number_format

    for r in layout["data_rows"]:
        if r not in proj.index:
            continue
        src = ws.cell(r, src_col)
        for y in fut:
            c = ws.cell(r, ycols[y])
            c.value = int(round(float(proj.loc[r, y])))
            style_from_src(c, src)

    # 옵션2: 확정 이후 기존 계획 구간을 시뮬레이션 값으로 대체 (기존 계획값은 메모 시트에 기록)
    ov_log = []
    for r, ser in ((extra or {}).get("overrides") or {}).items():
        for y, v in ser.items():
            if y in ycols:
                c = ws.cell(r, ycols[y])
                ov_log.append([layout["labels"][r], y, c.value if not (isinstance(c.value, str) and c.value.startswith("=")) else "(수식)", int(round(float(v)))])
                c.value = int(round(float(v)))

    first_r, last_r = min(layout["data_rows"]), max(layout["data_rows"])
    src_t = ws.cell(tr, src_col)
    for y in fut:
        c = ws.cell(tr, ycols[y])
        if isinstance(src_t.value, str) and src_t.value.startswith("="):
            c.value = Translator(src_t.value, origin=src_t.coordinate).translate_formula(c.coordinate)
        else:
            L = get_column_letter(ycols[y])
            c.value = f"=SUM({L}{first_r}:{L}{last_r})"
        style_from_src(c, src_t)

    for r in range(tr + 1, ws.max_row + 1):
        src = ws.cell(r, src_col)
        if isinstance(src.value, str) and src.value.startswith("="):
            for y in fut:
                c = ws.cell(r, ycols[y])
                c.value = Translator(src.value, origin=src.coordinate).translate_formula(c.coordinate)
                style_from_src(c, src)

    # 배경색: 확정 구간(2026~확정 연도) = 노랑, 추정 구간(이후~2045) = 연한 파랑
    conf = (extra or {}).get("conf_year")
    if conf:
        from openpyxl.styles import PatternFill
        f_conf = PatternFill("solid", start_color="FFE699", end_color="FFE699")
        f_est = PatternFill("solid", start_color="DDEBF7", end_color="DDEBF7")
        for y, col in ycols.items():
            if y < 2026:
                continue
            fill = f_conf if y <= conf else f_est
            for r in list(layout["data_rows"]) + [tr]:
                ws.cell(r, col).fill = fill
            if y > conf:
                ws.cell(hr, col).fill = f_est
        ws.cell(hr + 0, 1)  # no-op

    memo_name = "2045확장_적용내역"
    if memo_name in wb.sheetnames:
        del wb[memo_name]
    memo = wb.create_sheet(memo_name)
    memo.append(["항목", "내용"])
    if conf:
        memo.append(["배경색", f"2026~{conf}년 노랑(확정), {conf + 1}~{TARGET_END}년 연한 파랑(추정)"])
    memo.append(["기준(마지막 계획) 연도", base_end])
    memo.append(["학습 시작 연도", train_start])
    memo.append(["전체 적용 모델", MODEL_NAME.get(global_model, global_model)])
    memo.append(["마지막 해 값에서 이어붙이기", "예" if anchor else "아니오"])
    extra = extra or {}
    memo.append(["추가 옵션(사용자 조정)", "적용" if extra.get("on") else "미적용 (모델 추정값 그대로)"])
    if extra.get("on"):
        memo.append(["기울기 배율(%)", extra.get("mult_pct", 100)])
        memo.append(["감쇠계수", extra.get("phi", 1.0)])
    for nt in extra.get("notes", []):
        memo.append(list(nt))
    memo.append([])
    if ov_log:
        memo.append(["[옵션2] 대체된 기존 계획값", "연도", "기존 계획", "시뮬레이션"])
        for row in ov_log:
            memo.append([row[0], row[1], row[2], row[3]])
        memo.append([])
    memo.append(["용도", "적용 모델", "기울기 배율(%) 개별", "직접 증감률(%/년)"])
    for r in layout["data_rows"]:
        if r in used:
            rm = (extra.get("row_mult") or {}).get(r)
            rr = (extra.get("row_rate") or {}).get(r)
            memo.append([layout["labels"][r], MODEL_NAME.get(used[r], used[r]),
                         "" if rm is None else rm, "" if rr is None else rr])
    for col, w in (("A", 28), ("B", 32), ("C", 22), ("D", 22)):
        memo.column_dimensions[col].width = w
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


# ─────────────────────────────────────────────────────────
# 3. 파일 로딩
# ─────────────────────────────────────────────────────────
def _repo_plan_path():
    """저장소의 계획 엑셀: '2045_수정파일*.xlsx' 중 가장 최근(이름순) 파일 우선, 없으면 기존 파일명"""
    import glob
    try:
        bases = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
    except NameError:
        bases = [os.getcwd()]
    for d in bases:
        c = sorted(glob.glob(os.path.join(d, "2045_수정파일*.xlsx")))
        if c:
            return c[-1]
        p = os.path.join(d, REPO_PLAN_FILE)
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner=False)
def load_layouts(data: bytes):
    wb_f = load_workbook(io.BytesIO(data))
    wb_v = load_workbook(io.BytesIO(data), data_only=True)
    out = {}
    for name in wb_f.sheetnames:
        lay = parse_layout(wb_f[name], wb_v[name])
        if lay:
            out[name] = lay
    return out


# ─────────────────────────────────────────────────────────
# 3-1. 가정용 기온 시뮬레이션
#   ① 일 기온 → 난방도일(HDD) → 월(또는 일) 공급량 관계를 실적으로 적합  (데이터 추정)
#   ② 연평균 기온이 매년 +rate℃ 오른다고 가정하고, 일 기온 전체를 평행이동해 연간 물량 변화율을 계산
#   ③ 공동주택 신규유입(활황/비활황 주기) 증가율을 곱해 2036~2045 가정용 물량 산정
#   V(Y) = V(2035) × Π(1+신규유입 증가율) × 기온효과(Y)    ※ 2035년 계획값을 출발점으로 함
# ─────────────────────────────────────────────────────────
HH_TEMP_FILE = "기온_198001_202512.xlsx"
HH_SUPPLY_FILE = "공급량실적_계획_실적_MJ.xlsx"


def _repo_file(name):
    try:
        bases = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
    except NameError:
        bases = [os.getcwd()]
    for d in bases:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def _read_repo_bytes(name):
    p = _repo_file(name)
    if not p:
        return None
    with open(p, "rb") as f:
        return f.read()


def _household_rows(layout):
    """계획표에서 가정용 두 행(취사/개별난방, 중집난방)의 엑셀 행번호를 찾는다"""
    r5 = r6 = None
    for r, lab in layout["labels"].items():
        n = _norm(lab)
        if "주택용" not in n and "가정용" not in n:
            continue
        if "난방" in n and ("중집" in n or "중앙" in n):
            r6 = r
        elif "취사" in n or "개별" in n:
            r5 = r
    return r5, r6


@st.cache_data(show_spinner=False)
def load_daily_temp(data: bytes):
    df = pd.read_excel(io.BytesIO(data))
    dcol = next(c for c in df.columns if any(k in str(c) for k in ("날짜", "일자")))
    tcol = next(c for c in df.columns if "기온" in str(c) and "최" not in str(c))
    out = pd.DataFrame({"날짜": pd.to_datetime(df[dcol], errors="coerce"),
                        "T": pd.to_numeric(df[tcol], errors="coerce")}).dropna(subset=["날짜"]).sort_values("날짜")
    out["T"] = out["T"].interpolate(limit=3)          # 1~3일 결측은 보간
    out = out.dropna(subset=["T"])
    out["연"], out["월"] = out["날짜"].dt.year, out["날짜"].dt.month
    return out.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_household_monthly(data: bytes):
    """공급량 실적 시트에서 취사/개별난방(취사용+개별난방용) 월 공급량 [GJ]"""
    x = pd.ExcelFile(io.BytesIO(data))
    sh = next((s for s in x.sheet_names if "실적" in s), x.sheet_names[0])
    df = x.parse(sh)
    need = ["취사용", "개별난방용"]
    miss = [c for c in need + ["연", "월"] if c not in df.columns]
    if miss:
        raise ValueError(f"공급량 실적 시트에 {miss} 컬럼이 없습니다")
    df = df.dropna(subset=need + ["연", "월"])
    out = pd.DataFrame({"연": df["연"].astype(int).values, "월": df["월"].astype(int).values,
                        "S": (df[need].sum(axis=1) / 1000.0).values})      # MJ → GJ
    return out[out["S"] > 0].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_daily_sheet(data: bytes, name: str):
    """구글 시트를 내보낸 일별 파일(일자, 공급량(MJ), 평균기온) 읽기"""
    if name.lower().endswith(".csv"):
        df = None
        for enc in ("utf-8-sig", "cp949"):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc)
                break
            except Exception:
                continue
        if df is None:
            raise ValueError("CSV를 읽을 수 없습니다")
    else:
        df = pd.read_excel(io.BytesIO(data))
    cols = [str(c) for c in df.columns]
    dcol = next(c for c in cols if "일자" in c or "날짜" in c)
    scol = next((c for c in cols if "공급량" in c and "MJ" in c.upper()), None)
    div = 1000.0
    if scol is None:
        scol = next(c for c in cols if "공급량" in c)
        div = 1.0
    tcol = next(c for c in cols if "기온" in c and "최" not in c)
    df.columns = cols
    out = pd.DataFrame({"날짜": pd.to_datetime(df[dcol], errors="coerce"),
                        "S": pd.to_numeric(df[scol], errors="coerce") / div,
                        "T": pd.to_numeric(df[tcol], errors="coerce")}).dropna()
    out = out[out["S"] > 0]
    out["연"], out["월"] = out["날짜"].dt.year, out["날짜"].dt.month
    return out.reset_index(drop=True)


def _als(y, H, yi, nY, iters=150):
    """S = k_연도 × (a + b·HDD) 적합 (k: 연도별 규모효과, 교대최소제곱)"""
    k = np.ones(nY)
    for _ in range(iters):
        kk = k[yi]
        a0, b0 = np.linalg.lstsq(np.c_[kk, kk * H], y, rcond=None)[0]
        mu = a0 + b0 * H
        k = np.bincount(yi, y * mu, nY) / np.maximum(np.bincount(yi, mu * mu, nY), 1e-12)
        k = k / k.mean()
    fit = k[yi] * (a0 + b0 * H)
    return a0, b0, k, fit


@st.cache_data(show_spinner=False)
def fit_hdd_model(temp_df, obs_df, level):
    """기준온도(Tb)를 14~24℃에서 탐색해 설명력(R²)이 가장 높은 난방도일 모델을 선택"""
    best = None
    for Tb in np.arange(14.0, 24.01, 0.5):
        if level == "월":
            h = (np.maximum(0, Tb - temp_df["T"]).groupby([temp_df["연"], temp_df["월"]]).sum()
                 .rename("H").reset_index())
            m = obs_df.merge(h, on=["연", "월"])
        else:
            m = obs_df.copy()
            m["H"] = np.maximum(0, Tb - m["T"])
        if len(m) < 24:
            continue
        y, H = m["S"].values.astype(float), m["H"].values.astype(float)
        yrs, yi = np.unique(m["연"].values, return_inverse=True)
        a0, b0, k, fit = _als(y, H, yi, len(yrs))
        r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if best is None or r2 > best["r2"]:
            best = dict(Tb=float(Tb), a=float(a0), b=float(b0), r2=float(r2), n=int(len(m)),
                        k=pd.Series(k, index=yrs.astype(int)), level=level)
    return best


def parse_gsheet_household(csv_text: str):
    """구글 시트 CSV에서 '2018-01' 형식 월 헤더 + '취사용'/'개별난방용' 행을 찾아 월별 합계(GJ) 반환 (시트 단위 MJ)"""
    raw = pd.read_csv(io.StringIO(csv_text), header=None, dtype=str, keep_default_na=False)
    pat = re.compile(r"^\s*(\d{4})[-./](\d{1,2})\s*$")
    hdr = None
    for i in range(len(raw)):
        if sum(bool(pat.match(str(v))) for v in raw.iloc[i].values) >= 12:
            hdr = i
            break
    if hdr is None:
        raise ValueError("월 헤더(예: 2018-01)를 찾지 못했습니다")
    cols = {j: pat.match(str(v)).groups() for j, v in enumerate(raw.iloc[hdr].values) if pat.match(str(v))}

    def find_row(label):
        for i in range(hdr + 1, min(len(raw), hdr + 60)):
            if any(str(v).strip() == label for v in raw.iloc[i, :4].values):
                return i
        raise ValueError(f"'{label}' 행을 찾지 못했습니다")

    def num(v):
        v = str(v).replace(",", "").strip()
        try:
            return float(v)
        except ValueError:
            return np.nan
    r_a, r_b = find_row("취사용"), find_row("개별난방용")
    rows = []
    for j, (y, m) in cols.items():
        a, b = num(raw.iat[r_a, j]), num(raw.iat[r_b, j])
        if np.isnan(a) or np.isnan(b):
            continue
        rows.append((int(y), int(m), (a + b) / 1000.0))      # MJ → GJ
    out = pd.DataFrame(rows, columns=["연", "월", "S"])
    return out[out["S"] > 0].sort_values(["연", "월"]).reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_gsheet_household(sheet_id: str):
    import requests
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid=0"
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    return parse_gsheet_household(r.content.decode("utf-8", errors="replace"))


def get_household_monthly(sup_b):
    """월별 취사용+개별난방용 실적: 구글 시트 → (실패 시) 저장소 공급량 실적 엑셀 순서"""
    try:
        df = fetch_gsheet_household(GSHEET_ID)
        if len(df) >= 60:
            return df, "구글 시트 (취사용+개별난방용)"
    except Exception:
        pass
    if sup_b:
        return load_household_monthly(sup_b), "저장소 공급량 실적 엑셀 (구글 시트에 연결하지 못함)"
    return None, ""


def render_history_section(y0):
    """화면 상단: 2018~2025 가정용(취사용+개별난방용) 과거 실적과 추세"""
    if not st.toggle("📊 과거 실적 분석 (가정용 취사용+개별난방용)", value=False, key="hist_on",
                     help="켜면 가정용 과거 실적(월별 → 연간)과 기준연도 대비 증감·추세를 보여줍니다."):
        return
    st.subheader("📊 가정용 과거 실적 분석 (취사용+개별난방용)")
    sup_b = _read_repo_bytes(HH_SUPPLY_FILE)
    try:
        mdf, src = get_household_monthly(sup_b)
    except Exception as e:
        st.warning(f"과거 실적을 읽지 못했습니다: {e}")
        return
    if mdf is None:
        st.warning("월별 실적 데이터가 없습니다.")
        return
    Y1 = 2025
    mdf = mdf[mdf["연"] <= Y1]
    yrs_av = sorted(int(y) for y in mdf["연"].unique())
    opts = [y for y in yrs_av if y <= Y1 - 3]
    if not opts:
        st.warning("분석할 연도 데이터가 부족합니다.")
        return
    sel_col, _sp0 = st.columns([1, 2])
    with sel_col:
        Y0 = st.selectbox("기준연도 (이 해 대비 증감 비교)", opts, index=opts.index(2018) if 2018 in opts else 0,
                          key="hist_base_year", help=f"선택한 연도부터 {Y1}년까지의 실적과 추세를 보여줍니다.")
    temp_b = _read_repo_bytes(HH_TEMP_FILE)
    temp_df = load_daily_temp(temp_b) if temp_b else None
    calib, ref_years, normal = None, None, None
    if temp_df is not None:
        try:
            calib = fit_hdd_model(temp_df, mdf, "월")
        except Exception:
            calib = None
    # 월이 빠진 해는 모델로 보완
    filled = {}
    ann = mdf.groupby("연")["S"].sum()
    cnt = mdf.groupby("연")["S"].count()
    for y in range(Y0, Y1 + 1):
        if y in ann.index and cnt[y] < 12:
            miss = sorted(set(range(1, 13)) - set(mdf[mdf["연"] == y]["월"]))
            if calib is not None and y in calib["k"].index and temp_df is not None:
                add = 0.0
                for m in miss:
                    d = temp_df[(temp_df["연"] == y) & (temp_df["월"] == m)]
                    if len(d) == 0:
                        add = np.nan
                        break
                    add += calib["k"][y] * (calib["a"] + calib["b"] * float(np.maximum(0, calib["Tb"] - d["T"]).sum()))
                if not np.isnan(add):
                    ann[y] += add
                    filled[y] = miss
    ann = ann.reindex(range(Y0, Y1 + 1)).dropna()
    if len(ann) < 3:
        st.warning("분석할 연도 데이터가 부족합니다.")
        return
    rows = {"연": ann.index.tolist(), "실제": (ann.values / 1e6).tolist()}
    norm = None
    if calib is not None:
        full_y = _full_years(temp_df)
        ref_years = full_y[-10:]
        base = season_total(calib, temp_df, ref_years, 0.0)
        norm = pd.Series({y: calib["k"][y] * base for y in ann.index if y in calib["k"].index})
        rows["기온보정"] = [norm.get(y, np.nan) / 1e6 for y in ann.index]
    tbl = pd.DataFrame(rows).set_index("연")
    a0, a1 = tbl["실제"].iloc[0], tbl["실제"].iloc[-1]
    n = len(tbl) - 1
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{tbl.index[0]}년 공급량", f"{a0:,.2f} 백만GJ")
    c2.metric(f"{tbl.index[-1]}년 공급량", f"{a1:,.2f} 백만GJ", f"{a1 / a0 - 1:+.1%} ({tbl.index[0]}년 대비)")
    c3.metric(f"{tbl.index[0]}년 대비 증감률 (연평균)", f"{(a1 / a0) ** (1 / n) - 1:+.2%}")
    _xx = tbl.index.values.astype(float)
    _sl = np.polyfit(_xx, tbl["실제"].values, 1)[0]
    c4.metric("추세선 기울기", f"{_sl:+.2f} 백만GJ/년", f"{_sl / a0:+.2%} ({tbl.index[0]}년 대비 연평균)")
    x = tbl.index.values.astype(float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tbl.index, y=tbl["실제"], mode="lines+markers+text", name="실제 공급량",
                             line=dict(color="black", width=4), text=[f"{v:.1f}" for v in tbl["실제"]], textposition="top center"))
    allv = list(tbl["실제"].values)
    b1, b0 = np.polyfit(x, tbl["실제"].values, 1)
    fig.add_trace(go.Scatter(x=tbl.index, y=b0 + b1 * x, mode="lines", name="공급량 추세선",
                             line=dict(color="black", width=2, dash="dash")))
    allv += list(b0 + b1 * x)
    lo, hi = min(allv), max(allv)
    pad = (hi - lo) * 0.35 + 0.1
    fig.update_xaxes(dtick=1, tickformat="d")
    fig.update_yaxes(title="백만 GJ", tickformat=",.1f", range=[lo - pad, hi + pad])
    fig.update_layout(height=400, margin=dict(t=60, b=10), legend=dict(orientation="h", y=-0.2),
                      title=dict(text=f"취사용+개별난방용 연간 공급량 ({tbl.index[0]}∼{tbl.index[-1]}년)", x=0.01, xanchor="left", y=0.95, font=dict(size=15)))
    show_chart(fig)
    note = f"자료: {src}. "
    if filled:
        note += " / ".join(f"{y}년 {', '.join(str(m) + '월' for m in ms)}은 실적이 없어 기온-공급량 모델로 보완" for y, ms in filled.items()) + ". "
    note += "점선은 선택한 기준연도부터 2025년까지 실제 공급량의 직선 추세입니다. 연도별 공급량은 기온(추운 해·따뜻한 해)의 영향을 그대로 포함합니다."
    st.caption(note)
    with st.expander("📋 연도별 표", expanded=False):
        t = tbl.copy()
        t["실제 증감"] = t["실제"].pct_change()
        t = t[["실제", "실제 증감"]].rename(columns={"실제": "실제(백만GJ)"})
        t.index = [f"{i}년" for i in t.index]
        fm = {c: "{:,.2f}" for c in t.columns if "백만" in c}
        fm.update({c: "{:+.1%}" for c in t.columns if "증감" in c})
        st.dataframe(t.style.format(fm, na_rep=""), use_container_width=True)
    st.markdown("---")


def _full_years(temp_df):
    cnt = temp_df.groupby("연").size()
    return [int(y) for y in cnt.index if cnt[y] >= 360]


def season_total(calib, temp_df, ref_years, shift):
    """평년 기온(최근 N년 일 기온)을 shift℃ 평행이동했을 때의 연간 모델 물량(상대값)"""
    d = temp_df[temp_df["연"].isin(ref_years)]
    hdd = float(np.maximum(0, calib["Tb"] - (d["T"] + shift)).groupby(d["연"]).sum().mean())
    n = 12.0 if calib["level"] == "월" else 365.25
    return calib["a"] * n + calib["b"] * hdd


def _bell(pos, n):
    """활황기 안에서의 위치(0~n-1) → 0(시작·끝)~1(중간 최대) 종 모양"""
    sh = [np.sin(np.pi * k / (n - 1)) for k in range(n)]
    return sh[pos] / max(sh)


def simulate_household(v5, v6, years, calib, temp_df, ref_years, p):
    """기준연도(2035) 값에서 출발해 연도별 물량 산정
       취사/개별난방 = V × Π(1+신규유입 증가율) × 기온 효과
       중집난방      = 취사/개별난방과 같은 증감 비율(기준연도 대비)을 그대로 적용"""
    base = season_total(calib, temp_df, ref_years, p["dT0"])
    G = 1.0
    rows = []
    for Y in years:
        d = p["rate"] * (Y - p["base_year"])
        R = season_total(calib, temp_df, ref_years, p["dT0"] + d) / base
        pos = (Y - p["boom_start"]) % p["cycle"]
        boom = (Y >= p["boom_start"]) and pos < p["boom_len"]
        if boom:
            g = p["g_end"] if p["boom_len"] <= 1 else p["g_start"] + (p["g_end"] - p["g_start"]) * _bell(pos, p["boom_len"])
        else:
            g = p["g_non"]
        G *= 1 + g / 100.0
        rows.append(dict(연=Y, 기온상승=d, 활황=boom, 신규유입=g, G=G, R=R,
                         v5=v5 * G * R, v6=v6 * G * R,
                         v5_nw=v5 * G,        # 기온 상승 없음 (신규유입만)
                         v5_ng=v5 * R))       # 신규유입 없음 (기온만)
    return pd.DataFrame(rows).set_index("연")


def obs_temp_trends(temp_df):
    """관측 연평균 기온의 선형 추세(℃/년): 기간별 참고값"""
    ann = temp_df.groupby("연")["T"].mean()
    full = set(_full_years(temp_df))
    ann = ann[ann.index.isin(full)]
    last = int(ann.index.max())
    out = []
    for a in (1980, 2000, 2010, last - 9):
        x = ann.loc[a:last]
        if len(x) >= 5:
            out.append((a, last, float(np.polyfit(x.index.values, x.values, 1)[0])))
    return out


def render_household_section(layout, hist, hy, labels, base_end, y0, anchor_year, scope2):
    """화면 최상단: 가정용(취사/개별난방) 기온 시뮬레이션. 중집난방은 같은 증감 비율을 따라감.
       anchor_year : 시뮬레이션 출발(기준) 연도. 옵션1 = 계획 마지막 해(2035), 옵션2 = 확정 마지막 해(2029)
       반환: {apply, rows{엑셀행: Series(연도)}, notes[[항목,내용]]}"""
    out = {"apply": False, "rows": {}, "notes": []}
    st.subheader("🌡️ 가정용 기온 시뮬레이션 적용")
    r5, r6 = _household_rows(layout)
    if r5 is None or r6 is None:
        st.info("계획표에서 '주택용_취사/개별난방', '주택용_중집난방' 행을 찾지 못해 가정용 시뮬레이션을 건너뜁니다.")
        return out
    if anchor_year not in hist.columns or np.isnan(hist.loc[r5, anchor_year]) or np.isnan(hist.loc[r6, anchor_year]):
        st.warning(f"{anchor_year}년 가정용 값이 엑셀에 없어 시뮬레이션을 건너뜁니다. (옵션1로 바꾸거나 엑셀을 확인하세요)")
        return out

    apply = True  # 가정용 시뮬레이션은 항상 전체 추정에 반영
    half, _sp = st.columns([1, 1])
    with half:
        rate = st.number_input("연평균 기온 상승 (℃/년)", 0.0, 0.5, 0.117, 0.005, format="%.3f", key="hh_rate",
                               help="기본 0.117 = 2016∼2025년 관측 연평균 기온의 선형 추세. 아래 표에서 기간별 추세를 확인하세요.")
    start_txt = f"{anchor_year}년 {'확정' if scope2 else '계획'}값"
    trend_slot = half.container()
    with trend_slot:
        _tc1, _tc2 = st.columns([3, 1])
        with _tc2:
            ap_t = st.toggle("적용", value=True, key="hh_ap_t", help="끄면 기온 상승 효과를 반영하지 않습니다.")
    show_tr = True  # 기간별 추세 표는 항상 표시
    # ── 공동주택 신규유입(분양/입주) 요약표 : 기온 표 오른쪽 ──
    _bs = int(st.session_state.get("hh_bs", 2030)); _bl = int(st.session_state.get("hh_bl", 4))
    _cy = int(st.session_state.get("hh_cy", 10)); _lo = st.session_state.get("hh_g0", 0.3)
    _hi = st.session_state.get("hh_g1", 0.7); _gn = st.session_state.get("hh_gn", 0.0)
    _rows, _cur = [], None
    for _y in range(anchor_year + 1, TARGET_END + 1):
        _b = _y >= _bs and (_y - _bs) % _cy < _bl
        if _cur is None or _cur[2] != _b:
            _cur = [_y, _y, _b]; _rows.append(_cur)
        else:
            _cur[1] = _y
    _tb = pd.DataFrame([(f"{a}∼{b}", "분양/입주 증가 예상" if on else ("평시 (증가 없음)" if _gn == 0 else "평시 (소폭 증가)"),
                         f"+{_lo:g}∼{_hi:g}%/년" if on else f"+{_gn:g}%/년") for a, b, on in _rows],
                       columns=["기간", "공동주택 분양/입주", "신규유입 증가율"])
    _on = [r[2] for r in _rows]

    def _hl2(row):
        return ["background-color: #FFE699; font-weight: 700; color: #000" if _on[row.name] else "" for _ in row]
    with _sp:
        st.markdown("<div style='height:%dpx;font-weight:600;padding-top:6px'>공동주택 신규유입 물량</div>" % HH_TITLE_H, unsafe_allow_html=True)
        _nc1, _nc2 = st.columns([3, 1])
        with _nc2:
            ap_n = st.toggle("적용", value=True, key="hh_ap_n", help="끄면 공동주택 신규유입(분양/입주) 효과를 반영하지 않습니다.")
        st.table(_tb.style.hide(axis="index").apply(_hl2, axis=1)
                 .set_table_styles([{"selector": "th", "props": [("background-color", "#D9D9D9"), ("color", "#000"), ("font-weight", "700")]}])
                 .set_properties(**{"text-align": "center"}))
        st.caption("▶ 강조된 기간: 공동주택 분양/입주 증가로 신규유입 물량이 늘어나는 기간 (시작·끝 해는 낮고 중간 해가 최대)")
    _g0, _g1 = st.session_state.get("hh_g0", 0.3), st.session_state.get("hh_g1", 0.7)
    _lines = []
    if ap_t:
        _lines.append(f"- 연평균기온 {rate:g}도 상승 가정")
    if ap_n:
        _lines.append(f"- 공동주택 신규유입 {_g0:g}%∼{_g1:g}% 반영")
    st.info("\n".join(_lines) if _lines else "- 기온 상승·신규유입 모두 미적용 (출발 연도 값 유지)")

    # ── 데이터 ──
    temp_b, sup_b = _read_repo_bytes(HH_TEMP_FILE), _read_repo_bytes(HH_SUPPLY_FILE)
    u_t = u_s = u_d = None
    if temp_b is None or sup_b is None:
        with st.expander("📂 기온·공급량 데이터 (저장소에 파일이 없어 업로드가 필요합니다)", expanded=True):
            u_t = st.file_uploader("일 평균기온 엑셀 (기온_198001_202512.xlsx)", type=["xlsx"], key="hh_up_t")
            u_s = st.file_uploader("월별 공급량 실적 엑셀 (공급량실적_계획_실적_MJ.xlsx)", type=["xlsx"], key="hh_up_s")
    temp_b = u_t.getvalue() if u_t is not None else temp_b
    sup_b = u_s.getvalue() if u_s is not None else sup_b
    try:
        temp_df = load_daily_temp(temp_b) if temp_b else None
    except Exception as e:
        st.error(f"기온 파일을 읽을 수 없습니다: {e}")
        return out
    daily_df = None
    if u_d is not None:
        try:
            daily_df = load_daily_sheet(u_d.getvalue(), u_d.name)
            if len(daily_df) < 300:
                st.warning(f"일별 시트에서 공급량이 있는 날이 {len(daily_df)}일뿐이라 월 실적으로 보정합니다.")
                daily_df = None
        except Exception as e:
            st.warning(f"일별 시트를 읽지 못해 월 실적으로 보정합니다: {e}")
    if temp_df is None and daily_df is not None:
        temp_df = daily_df[["날짜", "T", "연", "월"]]
    if temp_df is None or (sup_b is None and daily_df is None):
        st.warning("기온·공급량 파일이 필요합니다. 위 '기온·공급량 데이터'에서 업로드하세요.")
        return out
    try:
        if daily_df is not None:
            src = st.radio("보정 기준", ["일별 시트 (업로드)", "월별 실적 (저장소)"], horizontal=True, key="hh_src") if sup_b else "일별 시트 (업로드)"
        else:
            src = "월별 실적 (저장소)"
        if src.startswith("일별"):
            calib = fit_hdd_model(temp_df, daily_df, "일")
        else:
            obs, _src = get_household_monthly(sup_b)
            calib = fit_hdd_model(temp_df, obs, "월")
    except Exception as e:
        st.error(f"기온-공급량 관계를 적합하지 못했습니다: {e}")
        return out
    if not calib or calib["b"] <= 0 or calib["a"] <= 0:
        st.error("기온-공급량 관계가 유효하지 않습니다(난방 민감도 ≤ 0). 데이터를 확인해주세요.")
        return out

    if show_tr:
        with trend_slot:
            trs = obs_temp_trends(temp_df)
            tr_df = pd.DataFrame([(f"{a}∼{b}", f"{t:+.3f}") for a, b, t in trs], columns=["기간", "추세 (℃/년)"])
            hit = [abs(t - rate) < 0.0005 for _, _, t in trs]  # 적용 중인 값과 같은 기간을 강조

            def _hl(row):
                on = hit[row.name]
                return ["background-color: #FFE699; font-weight: 700; color: #000" if on else "" for _ in row]
            sty_tr = (tr_df.style.hide(axis="index").apply(_hl, axis=1)
                      .set_table_styles([{"selector": "th", "props": [("background-color", "#D9D9D9"), ("color", "#000"), ("font-weight", "700")]}])
                      .set_properties(**{"text-align": "center"}))
            st.table(sty_tr)
            if any(hit):
                st.caption("▶ 강조된 기간의 추세를 적용했습니다.")

    # ── 시나리오 가정 ──
    v5, v6 = float(hist.loc[r5, anchor_year]), float(hist.loc[r6, anchor_year])
    full_y = _full_years(temp_df)
    with st.expander("⚙️ 시나리오 가정 (공동주택 신규유입 · 기준 기온)", expanded=False):
        a1, a2, a3 = st.columns(3)
        with a1:
            boom_start = st.number_input("활황 시작 연도", 2026, 2045, 2030, 1, key="hh_bs")
            boom_len = st.number_input("활황 기간 (년)", 1, 10, 4, 1, key="hh_bl", help="2030∼2033 = 4년")
            cycle = st.number_input("반복 주기 (년)", 5, 20, 10, 1, key="hh_cy", help="10년 주기 → 2040∼2045 재활황")
        with a2:
            g_start = st.number_input("활황기 증가율 최저 — 시작·끝 해 (%/년)", 0.0, 3.0, 0.3, 0.05, format="%.2f", key="hh_g0",
                                      help="활황기 첫 해와 마지막 해의 증가율. 중간으로 갈수록 커집니다.")
            g_end = st.number_input("활황기 증가율 최대 — 중간 해 (%/년)", 0.0, 3.0, 0.7, 0.05, format="%.2f", key="hh_g1",
                                    help="활황기 가운데 해의 증가율(종 모양으로 변함).")
            g_non = st.number_input("비활황기 증가율 (%/년)", -3.0, 3.0, 0.0, 0.05, format="%.2f", key="hh_gn",
                                    help="기온이 같을 때 신규 공동주택 유입으로 생기는 소폭 증가분(가정값).")
        with a3:
            n_ref = st.slider("평년 산정 기간 (최근 N년)", 5, min(30, len(full_y)), min(10, len(full_y)), key="hh_ref")
    dT0 = 0.0  # 출발 연도(3개년 롤링 평균 기온)를 평년 수준으로 보고 상승분만 더함
    ref_years = full_y[-n_ref:]
    p = dict(rate=rate if ap_t else 0.0, dT0=dT0, base_year=anchor_year, boom_start=int(boom_start), boom_len=int(boom_len),
             cycle=int(cycle), g_start=g_start if ap_n else 0.0, g_end=g_end if ap_n else 0.0, g_non=g_non if ap_n else 0.0)
    years = list(range(anchor_year + 1, TARGET_END + 1))
    sim = simulate_household(v5, v6, years, calib, temp_df, ref_years, p)

    # ── 근거 요약 ──
    s01 = season_total(calib, temp_df, ref_years, dT0 + 0.1) / season_total(calib, temp_df, ref_years, dT0) - 1
    s10 = season_total(calib, temp_df, ref_years, dT0 + 1.0) / season_total(calib, temp_df, ref_years, dT0) - 1
    kk5 = calib["k"].iloc[-5:]
    k_slope = np.polyfit(kk5.index.values, np.log(kk5.values), 1)[0] if len(kk5) >= 3 else np.nan
    per = "월" if calib["level"] == "월" else "일"
    # ── 결과 요약 (취사/개별난방 기준, 중집난방 제외) : 비교 기준은 그래프 시작 연도(2026) ──
    hy_a = [y for y in hy if 2026 <= y <= anchor_year]
    hist5 = hist.loc[r5, hy_a].astype(float)
    ref_y, v_ref = int(hist5.index[0]), float(hist5.iloc[0])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{ref_y}년 취사/개별난방" + (" (확정)" if ref_y <= anchor_year else ""), f"{v_ref:,.0f}")
    k2.metric("2040년", f"{sim.loc[2040, 'v5']:,.0f}", f"{sim.loc[2040, 'v5'] / v_ref - 1:+.1%}")
    k3.metric(f"{TARGET_END}년", f"{sim.loc[TARGET_END, 'v5']:,.0f}", f"{sim.loc[TARGET_END, 'v5'] / v_ref - 1:+.1%}")
    k4.metric(f"{TARGET_END}년 기온만 / 신규유입만 ({ref_y}년 대비)",
              f"{sim.loc[TARGET_END, 'v5_ng'] / v_ref - 1:+.1%} / {sim.loc[TARGET_END, 'v5_nw'] / v_ref - 1:+.1%}")
    M = 1e6
    figA = go.Figure()
    figA.add_trace(go.Scatter(x=hist5.index, y=hist5.values / M, mode="lines+markers",
                              name="확정" if scope2 else "계획/실적", line=dict(color="gray", width=3)))
    for col, nm, colr, dash, w in (("v5_nw", "기온 상승 없음 (신규유입만)", "#2ca02c", "dot", 2),
                                   ("v5_ng", "신규유입 없음 (기온만)", "#ff7f0e", "dot", 2),
                                   ("v5", "시뮬레이션 (기온+신규유입)", "black", "solid", 4)):
        figA.add_trace(go.Scatter(x=[anchor_year] + years, y=[v5 / M] + list(sim[col].values / M),
                                  mode="lines+markers" if col == "v5" else "lines",
                                  name=nm, line=dict(color=colr, width=w, dash=dash),
                                  hovertemplate="%{x}년: %{y:,.2f} 백만GJ<extra></extra>"))
    figA.add_vrect(x0=anchor_year + 0.5, x1=TARGET_END + 0.5, fillcolor="royalblue", opacity=0.07,
                   annotation_text="시뮬레이션", annotation_position="inside top")
    figA.update_xaxes(dtick=2, tickformat="d")
    figA.update_yaxes(title="백만 GJ", tickformat=",.1f")
    # Y축: 기존(0부터) 대비 변화가 약 2.5배 크게 보이도록 범위를 좁힘
    allv = np.concatenate([hist5.values, sim[["v5", "v5_nw", "v5_ng"]].values.ravel()]) / M
    span_old = allv.max() * 1.15
    half = max(span_old / 2.5 / 2, (allv.max() - allv.min()) * 0.6)
    mid = (allv.max() + allv.min()) / 2
    figA.update_yaxes(range=[mid - half, mid + half])
    figA.update_layout(height=460, margin=dict(t=70, b=10), legend=dict(orientation="h", y=-0.22),
                       title=dict(text="취사/개별난방 물량 (중집난방 제외)", x=0.01, xanchor="left", y=0.96, font=dict(size=15)))
    figB = go.Figure()
    tot_x = list(hist5.index) + years
    tot_y = list((hist5.values / v_ref - 1) * 100) + list((sim["v5"].values / v_ref - 1) * 100)
    figB.add_trace(go.Scatter(x=tot_x, y=tot_y, mode="lines+markers", name="합계 변화율",
                              line=dict(color="black", width=4), hovertemplate="%{x}년: %{y:+.2f}%<extra></extra>"))
    for nm, colr, yv in (("기온만 적용", "#ff7f0e", (sim["v5_ng"].values / v_ref - 1) * 100),
                         ("신규유입만 적용", "#2ca02c", (sim["v5_nw"].values / v_ref - 1) * 100)):
        figB.add_trace(go.Scatter(x=[anchor_year] + years, y=[(v5 / v_ref - 1) * 100] + list(yv), mode="lines+markers", name=nm,
                                  line=dict(color=colr, width=2), hovertemplate="%{x}년: %{y:+.2f}%<extra></extra>"))
    figB.add_hline(y=0, line_color="gray", line_width=1)
    figB.update_xaxes(dtick=2, tickformat="d")
    ymax = max(10.0, 1.6 * max(abs(sim["v5_ng"] / v_ref - 1).max() * 100, abs(sim["v5_nw"] / v_ref - 1).max() * 100, max(abs(v) for v in tot_y)))
    figB.update_yaxes(title=f"{ref_y}년 대비 (%)", ticksuffix="%", range=[-ymax, ymax])
    figB.update_layout(height=420, margin=dict(t=70, b=10), legend=dict(orientation="h", y=-0.22),
                       title=dict(text=f"{ref_y}년 대비 변화율과 요인 분해", x=0.01, xanchor="left", y=0.96, font=dict(size=15)))
    show_chart(figA)
    show_chart(figB)
    st.caption(f"중집난방은 취사/개별난방과 같은 비율로 증감합니다: {anchor_year}년 {v6:,.0f} → "
               f"2040년 {sim.loc[2040, 'v6']:,.0f} → {TARGET_END}년 {sim.loc[TARGET_END, 'v6']:,.0f} ({sim.loc[TARGET_END, 'v6'] / v6 - 1:+.1%}).")

    with st.expander("📋 연도별 산정표 (취사/개별난방)", expanded=False):
        t = pd.DataFrame({
            "구분": np.where(sim["활황"], "활황기", "비활황기"),
            f"기온 상승(℃, {anchor_year}년 대비)": sim["기온상승"],
            "신규유입 증가율(%)": sim["신규유입"],
            "기온 효과(누적)": sim["R"] - 1,
            "신규유입 효과(누적)": sim["G"] - 1,
            labels[r5]: sim["v5"],
        })
        t["전년 대비"] = t[labels[r5]].pct_change()
        t.loc[years[0], "전년 대비"] = sim.loc[years[0], "v5"] / v5 - 1
        t.index = [f"{y}년" for y in t.index]
        st.dataframe(t.style.format({f"기온 상승(℃, {anchor_year}년 대비)": "{:.3f}", "신규유입 증가율(%)": "{:.2f}",
                                      "기온 효과(누적)": "{:+.2%}", "신규유입 효과(누적)": "{:+.2%}",
                                      labels[r5]: "{:,.0f}", "전년 대비": "{:+.2%}"}), use_container_width=True)
        st.caption("산식: V(Y) = V(출발연도) × Π(1+신규유입 증가율) × 기온 효과(Y). 기온 효과는 평년 일 기온을 평행이동해 난방도일을 다시 계산한 값입니다. "
                   "일 기온을 균등하게 올리므로 겨울철이 더 빨리 오르는 지구온난화 패턴은 반영하지 않습니다.")
    st.caption("※ 가정용을 확정(위 토글)하면 취사/개별난방과 중집난방 값이 아래 전체 추정·그래프·엑셀에 들어가며, 두 행에는 추세 모델·기울기 옵션이 적용되지 않습니다.")
    st.markdown("---")

    out["apply"] = bool(apply)
    out["rows"] = {r5: sim["v5"], r6: sim["v6"]}
    out["notes"] = [
        ["가정용 기온 시뮬레이션", "적용(확정)" if apply else "미적용"],
        ["추정 범위", f"옵션2: {anchor_year + 1}~{TARGET_END}년 ({anchor_year}년까지 확정)" if scope2 else f"옵션1: {anchor_year + 1}~{TARGET_END}년"],
        ["기온 상승 적용", f"적용 ({rate:g}℃/년)" if ap_t else "미적용"],
        ["공동주택 신규유입 적용", "적용" if ap_n else "미적용"],
        ["난방도일 기준온도(℃) / R²", f"{calib['Tb']:.1f} / {calib['r2']:.3f}"],
        ["기온 +0.1℃ 영향(연간 물량)", f"{s01:+.2%}"],
        ["평년 산정 기간", f"{ref_years[0]}~{ref_years[-1]}"],
        ["공동주택 활황기", f"{int(boom_start)}년부터 {int(boom_len)}년간, {int(cycle)}년 주기, 증가율 {g_start:.2f}~{g_end:.2f}%/년(시작·끝 최저, 중간 최대)"],
        ["비활황기 증가율(%/년)", g_non],
        ["중집난방", "취사/개별난방과 같은 증감 비율(출발연도 대비) 적용"],
    ]
    return out


# ─────────────────────────────────────────────────────────
# 최종 확정 공급량 요약 (별도 엑셀 업로드 → 폭포수 차트)
# ─────────────────────────────────────────────────────────
FIN_GROUPS = {  # 심플버전 묶음
    "가정용": ["주택용_취사/개별난방", "주택용_중집난방"],
    "산업용": ["산업용"],
    "수송용": ["수송용(BIO포함)"],
    "연료전지": ["연료전지용"],
}


@st.cache_data(show_spinner=False)
def parse_final_workbook(data: bytes):
    """최종 확정 엑셀 → (용도별 연도 표, 합계 행, 시트명). 보이는 시트 중 마지막 시트를 사용"""
    wb = load_workbook(io.BytesIO(data), data_only=True)
    vis = [w for w in wb.worksheets if w.sheet_state == "visible"] or wb.worksheets
    ws = vis[-1]
    hdr = None
    for r in range(1, 15):
        ys = {c: int(YEAR_RE.match(str(ws.cell(r, c).value)).group(1))
              for c in range(1, ws.max_column + 1)
              if ws.cell(r, c).value is not None and YEAR_RE.match(str(ws.cell(r, c).value))}
        if len(ys) >= 5:
            hdr = (r, ys)
            break
    if hdr is None:
        raise ValueError("연도 머리글(2026년, 2027년 …)을 찾지 못했습니다.")
    hr, ycols = hdr
    lab_col = min(ycols) - 1
    while lab_col > 1 and ws.cell(hr, lab_col).value is None:
        lab_col -= 1
    rows, total = {}, None
    for r in range(hr + 1, ws.max_row + 1):
        lab = ws.cell(r, lab_col).value
        if lab is None:
            continue
        lab = str(lab).strip()
        vals = {y: ws.cell(r, c).value for c, y in ycols.items()}
        vals = {y: float(v) for y, v in vals.items() if isinstance(v, (int, float))}
        if lab in TOTAL_LABELS:
            total = pd.Series(vals).sort_index()
            break
        if vals:
            rows[lab] = vals
    if not rows:
        raise ValueError("용도별 행을 찾지 못했습니다.")
    df = pd.DataFrame(rows).T.sort_index(axis=1)
    return df, total, ws.title


FIN_FIXED_NAME = "최종_공급량.xlsx"


def _final_repo_path():
    """저장소의 최종 확정 파일: '최종_공급량.xlsx'(고정 이름) 우선, 없으면 이름에 '최종' 또는 '수정필요'가 들어간 엑셀(이름순 마지막)"""
    import glob
    try:
        bases = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
    except NameError:
        bases = [os.getcwd()]
    for d in bases:
        p = os.path.join(d, FIN_FIXED_NAME)
        if os.path.exists(p):
            return p
        c = sorted(f for f in glob.glob(os.path.join(d, "*.xlsx"))
                   if not os.path.basename(f).startswith("~$")
                   and ("최종" in os.path.basename(f) or "수정필요" in os.path.basename(f)))
        if c:
            return c[-1]
    return None


def render_final_summary():
    st.markdown("---")
    st.markdown("### 📊 전체 공급량 요약 보기")
    repo_p = _final_repo_path()
    up = st.file_uploader("다른 파일로 보려면 엑셀 업로드 (선택)" if repo_p else "최종 확정 공급량 엑셀 업로드 (2026∼2045)",
                          type=["xlsx"], key="fin_up",
                          help="저장소에 올려둔 최종 확정 파일을 먼저 읽고, 여기에 파일을 올리면 올린 파일을 우선 사용합니다.")
    if up is not None:
        fin_bytes, fin_name = up.getvalue(), up.name
    elif repo_p:
        with open(repo_p, "rb") as f:
            fin_bytes, fin_name = f.read(), os.path.basename(repo_p)
    else:
        st.caption("저장소에 최종 확정 파일(예: 최종_공급량.xlsx)이 없습니다. 엑셀을 올리면 기준연도 대비 대상연도의 용도별 증감 차트가 나타납니다.")
        return
    try:
        df, total, sheet = parse_final_workbook(fin_bytes)
    except Exception as e:
        st.error(f"파일을 읽지 못했습니다: {e}")
        return
    df = df.fillna(0.0)
    years = [int(y) for y in df.columns]
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    by = c1.selectbox("기준연도", years, index=0, key="fin_by")
    ty = c2.selectbox("대상연도", [y for y in years if y != by], index=len([y for y in years if y != by]) - 1, key="fin_ty")
    simple = c3.toggle("심플버전", value=True, key="fin_simple", help="켜면 가정용·산업용·수송용·연료전지·기타로 묶어서, 끄면 용도별로 모두 보여줍니다.")
    c4.caption(f"자료: {'업로드' if up is not None else '저장소'} 파일 '{fin_name}' · '{sheet}' 시트 · 단위 GJ")

    d = (df[ty] - df[by])
    if simple:
        used = set()
        items = []
        for g, members in FIN_GROUPS.items():
            m = [x for x in members if x in d.index]
            used.update(m)
            items.append((g, float(d[m].sum()) if m else 0.0))
        rest = [x for x in d.index if x not in used]
        items.append(("기타", float(d[rest].sum())))
    else:
        items = [(k, float(v)) for k, v in d.items() if abs(v) > 0 or df.loc[k, by] != 0 or df.loc[k, ty] != 0]
    v0, v1 = float(df[by].sum()), float(df[ty].sum())
    diff = v1 - v0
    if total is not None and by in total.index and ty in total.index and abs(total[by] - v0) > 1:
        st.warning(f"용도별 행의 합({v0:,.0f})이 엑셀 '합계'({total[by]:,.0f})와 다릅니다. 용도별 합을 기준으로 그렸습니다.")

    k1, k2, _ = st.columns([1, 1, 1])
    k1.metric(f"① {by} 확정", f"{v0:,.0f} GJ")
    k2.metric(f"② {ty} 확정", f"{v1:,.0f} GJ", f"{diff:+,.0f} ({v1 / v0:.1%})")

    st.markdown(f"#### ① {by}년 대비 {ty}년 용도별 증감")
    x = [f"{by}년 확정"] + [k for k, _ in items] + [f"{ty}년 확정"]
    meas = ["absolute"] + ["relative"] * len(items) + ["total"]
    ys = [v0] + [v for _, v in items] + [v1]
    txt = [f"{v0:,.0f}"] + [f"{v:+,.0f}" for _, v in items] + [f"{v1:,.0f}"]
    lv, run = [v0, v1], v0
    for _, v in items:
        run += v
        lv.append(run)
    lo, hi = min(lv), max(lv)
    span = max(hi - lo, hi * 0.01)
    fig = go.Figure(go.Waterfall(
        x=x, y=ys, measure=meas, text=txt, textposition="outside", textfont=dict(size=18, color="#1f2937"),
        connector=dict(line=dict(color="#aab2bd", width=1, dash="dot")),
        increasing=dict(marker=dict(color="#f2b179")), decreasing=dict(marker=dict(color="#9dc3e6")),
        totals=dict(marker=dict(color="#1f3a5f")),
        hovertemplate="%{x}<br>%{text} GJ<extra></extra>"))
    fig.update_layout(
        height=520, showlegend=False, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
        yaxis=dict(range=[0, hi * 1.24], tickformat=",", gridcolor="#e6e9ee", title="GJ"),
        xaxis=dict(showgrid=False))
    arrow, word = ("▼", "감소") if diff < 0 else ("▲", "증가")
    fig.add_annotation(x=x[-1], y=hi * 1.13, xanchor="center", showarrow=False,
                       text=f"<b>[{arrow} {abs(diff):,.0f} {word}]</b><br><span style='font-size:17px;color:#4b5563'>{by}년 대비 {v1 / v0:.1%}</span>",
                       font=dict(size=21, color="#c0392b" if diff < 0 else "#1e7e34"))
    show_chart(fig)

    with st.expander("📋 용도별 상세표"):
        t = pd.DataFrame({f"{by}년": df[by], f"{ty}년": df[ty], "증감": d, "증감률": (df[ty] / df[by].replace(0, np.nan) - 1)})
        t.loc["합계"] = [v0, v1, diff, v1 / v0 - 1]
        st.dataframe(t.style.format({f"{by}년": "{:,.0f}", f"{ty}년": "{:,.0f}", "증감": "{:+,.0f}", "증감률": "{:+.1%}"}, na_rep="-"),
                     use_container_width=True)


# ─────────────────────────────────────────────────────────
# 4. 상관도 분석 (요인 시트 기반) — 화면 최하단
#   목적: 대구 인구는 줄어드는데 가정용 공급량은 조금씩 늘어나는 이유를 데이터로 확인
#   가설1) 기온 영향을 걷어내도 가정용 공급량은 늘고 있다
#   가설2) 총인구수는 줄지만 세대수는 늘어 '세대당 기저 사용량' 때문에 공급량이 는다 (세대원수 감소)
#   가설3) 신축 아파트 입주(매년 2만세대 내외)가 세대수 증가 → 공급량 증가로 이어진다
#   ※ 시계열끼리의 상관은 '같이 늘거나 줄어서' 생기는 가짜 상관이 많으므로,
#      원값 상관 / 전년동월 증감률 상관 / 기온 제거 후 상관 / 회귀(기온 통제)를 함께 봅니다.
# ─────────────────────────────────────────────────────────
import math

FACTOR_SHEET_ID = "1DQ9tpJA3QSKLhRfbS_DVYQTxNb3xYvD-UbGC1ofnCiA"
FACTOR_SHEET_URL = f"https://docs.google.com/spreadsheets/d/{FACTOR_SHEET_ID}/export?format=csv&gid=0"
FACTOR_SHEET_LINK = f"https://docs.google.com/spreadsheets/d/{FACTOR_SHEET_ID}/edit?gid=0#gid=0"

# (표준 컬럼명, 시트 헤더에서 찾을 키워드 후보) — 헤더에 키워드가 '포함'되면 해당 열로 인식
FACTOR_COLS = [
    ("개별난방GJ", ("판매량(GJ)", "판매량 (GJ)")),   # 개별난방 판매량 (GJ)
    ("개별난방m3", ("판매량(m3)", "판매량 (m3)", "판매량(㎥)")),
    ("시트공급량", ("공급량",)),
    ("유효일수", ("유효일수",)),
    ("평균기온", ("평균기온",)),
    ("최저기온", ("최저기온",)),
    ("최고기온", ("최고기온",)),
    ("체감온도", ("체감온도",)),
    ("총인구수", ("총인구수", "총인구")),
    ("세대수", ("세대수",)),
    ("인구순이동", ("순이동",)),
    ("고령인구수", ("고령인구",)),
    ("소비자물가지수", ("물가",)),
    ("청구전_대구만", ("대구만",)),                  # '청구전(대구만)' 열 — '청구전'보다 먼저 인식해야 함
    ("청구전", ("청구전",)),
    ("신규입주세대", ("입주", "준공", "신축")),   # 시트에 열을 추가하면 자동 인식 (월별 또는 연 1회 값)
]

TARGET_IND = "개별난방 판매량 (요인 시트, GJ)"
TARGET_HH = "가정용 (취사용+개별난방용 월 공급량)"
TARGET_SHEET = "요인 시트의 공급량 열 (전 용도 합계)"
TEMP_COLS = ["평균기온", "최저기온", "최고기온", "체감온도"]
DIFF_COLS = set(TEMP_COLS + ["전월평균기온", "인구순이동", "유효일수", "신규입주세대"])   # YoY를 '차이'로 계산할 열 (나머지는 %)
MATRIX_ORDER = ["공급량", "평균기온", "전월평균기온", "최저기온", "최고기온", "체감온도", "유효일수",
                "총인구수", "세대수", "세대당인구", "고령인구수", "인구순이동",
                "소비자물가지수", "청구전", "청구전_대구만", "신규입주세대", "세대당공급량", "청구전당공급량"]
SUPPLY_DERIVED = {"세대당공급량", "청구전당공급량"}


# ── 데이터 로딩 ────────────────────────────────────────────
def _to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False)
                         .str.replace("%", "", regex=False).str.replace(" ", "", regex=False), errors="coerce")


def parse_factor_frame(raw):
    """요인 시트(DataFrame) → 표준 컬럼명 DataFrame[날짜, 연, 월, 각 요인]"""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = next((c for c in raw.columns if c in ("날짜", "일자", "연월", "date", "Date")), raw.columns[0])
    out = pd.DataFrame({"날짜": pd.to_datetime(raw[date_col], errors="coerce")})
    used = {date_col}
    for std, keys in FACTOR_COLS:
        col = next((c for c in raw.columns if c not in used and any(k in c for k in keys)), None)
        if col is not None:
            used.add(col)
            out[std] = _to_num(raw[col])
    out = out.dropna(subset=["날짜"])
    out["연"] = out["날짜"].dt.year.astype(int)
    out["월"] = out["날짜"].dt.month.astype(int)
    out = out.sort_values("날짜").drop_duplicates(["연", "월"]).reset_index(drop=True)
    return out


def parse_factor_sheet_text(text):
    """요인 시트 CSV 전체 → DataFrame.
    시트 안에 '날짜'로 시작하는 표가 여러 개(예: 맨 위 표 + 73행부터 새로 붙인 표) 있어도 각각 읽어서 합칩니다.
    가장 긴 표를 기본으로 하고, 다른 표에만 있는 열(유효일수·체감온도·순이동·고령인구·물가 등)은 같은 연월에 채워 넣습니다."""
    raw = pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False)
    date_pat = re.compile(r"^\s*\d{4}[-./]\d{1,2}")
    blocks, cur = [], None
    for _, row in raw.iterrows():
        v = [str(x).strip() for x in row.values]
        if v[0] == "날짜":
            cur = dict(header=v, rows=[])
            blocks.append(cur)
        elif cur is not None and date_pat.match(v[0]):
            cur["rows"].append(v)
        elif cur is not None and cur["rows"]:
            cur = None                                  # 빈 줄 등을 만나면 그 표는 끝
    frames = []
    for b in blocks:
        if not b["rows"]:
            continue
        keep = [i for i, h in enumerate(b["header"]) if h]          # 머리글이 비어 있는 열(메모 등)은 제외
        df = pd.DataFrame([[r[i] for i in keep] for r in b["rows"]], columns=[b["header"][i] for i in keep])
        frames.append(parse_factor_frame(df))
    if not frames:
        raise ValueError("'날짜' 머리글이 있는 표를 찾지 못했습니다")
    frames.sort(key=len, reverse=True)
    out = frames[0].set_index(["연", "월"])
    for f in frames[1:]:
        out = out.combine_first(f.set_index(["연", "월"]).drop(columns=["날짜"], errors="ignore"))
    out = out.reset_index()
    out["날짜"] = pd.to_datetime(dict(year=out["연"], month=out["월"], day=1))
    return out.sort_values("날짜").reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=900)
def load_factor_sheet_2045(url: str):
    import requests
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return parse_factor_sheet_text(r.content.decode("utf-8", errors="replace")), None
    except Exception as e:
        return None, f"요인 시트를 불러오지 못했습니다: {e}"


def avail_cols(df, cols, minn=12):
    """값이 minn개 이상 채워진 열만"""
    return [c for c in cols if c in df.columns and df[c].notna().sum() >= minn]


def build_corr_base(factor_df, hh_df, target):
    """월별 분석용 표: 연·월 기준으로 공급량(GJ)과 요인을 합침"""
    df = factor_df.copy()
    if target == TARGET_IND:
        if "개별난방GJ" not in df.columns:
            return None
        df["공급량"] = df["개별난방GJ"]                    # 이미 GJ 단위
    elif target == TARGET_HH:
        if hh_df is None or hh_df.empty:
            return None
        df = df.merge(hh_df.rename(columns={"S": "공급량"})[["연", "월", "공급량"]], on=["연", "월"], how="inner")
    else:
        if "시트공급량" not in df.columns:
            return None
        df["공급량"] = df["시트공급량"] / 1000.0          # MJ → GJ
    df = df.drop(columns=["시트공급량", "개별난방GJ", "개별난방m3"], errors="ignore")
    df = df[df["공급량"].notna() & (df["공급량"] > 0)].reset_index(drop=True)
    return df


def add_lag(df):
    """전월평균기온: 판매량은 검침(청구) 기준이라 같은 달이 아니라 전월 기온을 따라 움직입니다."""
    d = df.copy()
    if "평균기온" in d.columns and "연" in d.columns and "월" in d.columns:
        key = d["연"].astype(int) * 12 + d["월"].astype(int)
        mp = dict(zip(key, d["평균기온"]))
        d["전월평균기온"] = (key - 1).map(mp)
    return d


def add_derived(df):
    d = df.copy()
    if "총인구수" in d.columns and "세대수" in d.columns:
        d["세대당인구"] = d["총인구수"] / d["세대수"].replace(0, np.nan)
    if "세대수" in d.columns:
        d["세대당공급량"] = d["공급량"] * 1000.0 / d["세대수"].replace(0, np.nan)      # MJ/세대·월
    if "청구전" in d.columns:
        d["청구전당공급량"] = d["공급량"] * 1000.0 / d["청구전"].replace(0, np.nan)    # MJ/청구전·월
    return d


# ── 기온 영향 분리 ─────────────────────────────────────────
def fit_temp_poly(df, T="평균기온", y="공급량", deg=3):
    m = df[[T, y]].dropna()
    if len(m) < 24:
        return None
    coef = np.polyfit(m[T].values.astype(float), m[y].values.astype(float), deg)
    pred = np.polyval(coef, m[T].values)
    ss_res = float(((m[y].values - pred) ** 2).sum())
    ss_tot = float(((m[y].values - m[y].values.mean()) ** 2).sum())
    return dict(coef=coef, r2=1 - ss_res / ss_tot if ss_tot > 0 else np.nan, n=int(len(m)), T=T)


def temp_adjust(df, fit):
    """기온보정공급량 = 실제 − f(그달 실제기온) + f(그달 평년기온).  평년기온 = 분석 기간의 월별 평균"""
    out = df.copy()
    f = lambda t: np.polyval(fit["coef"], np.asarray(t, float))
    Tc = fit.get("T", "평균기온")
    clim = out.groupby("월")[Tc].mean()
    out["기온효과"] = f(out[Tc].values)
    out["비기온잔차"] = out["공급량"] - out["기온효과"]
    out["기온보정공급량"] = out["공급량"] - out["기온효과"] + f(out["월"].map(clim).values)
    return out


# ── 전년동월 대비(YoY) ─────────────────────────────────────
def yoy_mixed(df, cols):
    """각 열의 전년 동월 대비 변화: DIFF_COLS는 차이, 나머지는 증감률(%)"""
    d = df.reset_index(drop=True)
    prev = d[["연", "월"] + cols].copy()
    prev["연"] = prev["연"] + 1
    m = d[["연", "월"]].merge(prev, on=["연", "월"], how="left")
    res = pd.DataFrame({"연": d["연"], "월": d["월"]})
    for c in cols:
        cur, pv = d[c].values.astype(float), m[c].values.astype(float)
        if c in DIFF_COLS:
            res[c] = cur - pv
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                res[c] = np.where(pv != 0, (cur / pv - 1) * 100, np.nan)
    return res


# ── 회귀 (numpy OLS) ───────────────────────────────────────
def ols_fit(y, X, names):
    y, X = np.asarray(y, float), np.asarray(X, float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    y, X = y[ok], X[ok]
    n, p = X.shape
    if n <= p + 2:
        return None
    A = np.column_stack([np.ones(n), X])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ beta
    dof = n - A.shape[1]
    s2 = float(res @ res) / dof
    se = np.sqrt(np.maximum(np.diag(s2 * np.linalg.pinv(A.T @ A)), 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    try:
        from scipy import stats as _st
        pv = 2 * (1 - _st.t.cdf(np.abs(t), dof))
    except Exception:
        pv = np.array([math.erfc(abs(v) / math.sqrt(2)) if np.isfinite(v) else np.nan for v in t])
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(res @ res) / ss_tot if ss_tot > 0 else np.nan
    adj = 1 - (1 - r2) * (n - 1) / dof
    vif = [np.nan]
    for j in range(p):
        if p == 1:
            vif.append(1.0)
            continue
        others = np.delete(X, j, axis=1)
        B = np.column_stack([np.ones(n), others])
        bj = np.linalg.lstsq(B, X[:, j], rcond=None)[0]
        rj = X[:, j] - B @ bj
        sst = float(((X[:, j] - X[:, j].mean()) ** 2).sum())
        r2j = 1 - float(rj @ rj) / sst if sst > 0 else np.nan
        vif.append(1 / (1 - r2j) if r2j is not None and r2j < 0.999999 else np.inf)
    return dict(names=["절편"] + list(names), coef=beta, se=se, t=t, p=pv, r2=r2, adj_r2=adj, n=int(n), vif=vif)


def temp_design(T, center):
    z = np.asarray(T, float) - center
    return np.column_stack([z, z ** 2, z ** 3])


def reg_table(fit, hide_vif=("기온", "기온²", "기온³")):
    t = pd.DataFrame({"변수": fit["names"], "계수": fit["coef"], "표준오차": fit["se"],
                      "t값": fit["t"], "p값": fit["p"], "VIF": fit["vif"]})
    t.loc[t["변수"].isin(hide_vif) | (t["변수"] == "절편"), "VIF"] = np.nan
    return t


def show_reg_table(fit):
    t = reg_table(fit)
    st.dataframe(t.style.format({"계수": "{:,.4f}", "표준오차": "{:,.4f}", "t값": "{:.2f}",
                                 "p값": "{:.4f}", "VIF": "{:.1f}"}, na_rep="-"),
                 use_container_width=True, hide_index=True)
    bad = t[(t["VIF"] > 10) & t["VIF"].notna()]
    if len(bad):
        st.warning("⚠️ VIF가 10을 넘는 변수가 있습니다 (" + ", ".join(bad["변수"]) +
                   "). 설명변수끼리 거의 같이 움직여서 계수를 따로 해석하기 어렵습니다. 하나만 남기고 다시 확인하세요.")


# ── 연간 집계 ──────────────────────────────────────────────
def annual_table(df):
    d = df.copy()
    sum_cols = [c for c in ["공급량", "기온보정공급량", "인구순이동"] if c in d.columns]
    mean_cols = [c for c in ["평균기온", "총인구수", "세대수", "청구전", "고령인구수", "소비자물가지수"] if c in d.columns]

    def _sum(s):
        return s.sum() if s.count() == 12 else np.nan

    def _mean(s):
        return s.mean() if s.count() == 12 else np.nan

    g = d.groupby("연")
    parts = [g[c].agg(_sum).rename(c) for c in sum_cols] + [g[c].agg(_mean).rename(c) for c in mean_cols]
    if "신규입주세대" in d.columns:
        parts.append(g["신규입주세대"].agg(lambda s: s.sum() if s.count() >= 1 else np.nan).rename("신규입주세대"))
    a = pd.concat(parts, axis=1)
    if "공급량" in a.columns:
        a = a.dropna(subset=["공급량"])
    if "총인구수" in a.columns and "세대수" in a.columns:
        a["세대당인구"] = a["총인구수"] / a["세대수"]
    if "세대수" in a.columns:
        a["세대당공급량(MJ)"] = a["공급량"] * 1000.0 / a["세대수"]
        if "기온보정공급량" in a.columns:
            a["세대당기온보정공급량(MJ)"] = a["기온보정공급량"] * 1000.0 / a["세대수"]
    a.index = a.index.astype(int)
    return a


def cagr(first, last, years):
    if years <= 0 or not first or not last or first <= 0 or last <= 0:
        return np.nan
    return (last / first) ** (1 / years) - 1


def _scatter_fit(x, y, text, xl, yl, title, height=400):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    fig = go.Figure()
    n = int(ok.sum())
    if n < 3:
        return fig, np.nan, np.nan, np.nan, n
    xs, ys = x[ok], y[ok]
    tx = np.asarray(list(text), dtype=object)[ok]
    b1, b0 = np.polyfit(xs, ys, 1)
    r = float(np.corrcoef(xs, ys)[0, 1])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text" if n <= 25 else "markers", text=tx,
                             textposition="top center", name="관측",
                             marker=dict(size=9, color="#2563eb", opacity=0.8)))
    xx = np.array([xs.min(), xs.max()])
    fig.add_trace(go.Scatter(x=xx, y=b0 + b1 * xx, mode="lines", name=f"추세선 (r={r:+.2f})",
                             line=dict(color="#e8501a", width=2.5, dash="dash")))
    fig.update_layout(height=height, title=dict(text=title, font=dict(size=14)),
                      xaxis_title=xl, yaxis_title=yl, margin=dict(t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    fig.update_yaxes(tickformat=",")
    fig.update_xaxes(tickformat=",")
    return fig, r, b1, b0, n


def _corr_heatmap(corr, height=560):
    labels = list(corr.columns)
    z = corr.values
    text = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
        text=text, texttemplate="%{text}", textfont=dict(size=11),
        hovertemplate="%{y} × %{x}<br>상관계수 %{z:.3f}<extra></extra>", colorbar=dict(title="r")))
    fig.update_layout(height=height, margin=dict(t=20, b=40, l=20, r=20),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="bottom", tickangle=-35)
    return fig


# ── 화면: 탭별 ─────────────────────────────────────────────
def _tab_matrix(df, method):
    cand = avail_cols(df, MATRIX_ORDER)
    default = [c for c in cand if c not in SUPPLY_DERIVED]
    sel = st.multiselect("분석 변수", cand, default=default, key="corr_vars")
    mode = st.radio("데이터 형태",
                    ["원값(수준)", "전년동월 대비 변화(YoY) — 추세로 인한 가짜 상관 제거",
                     "기온 영향 제거 — 공급량을 '기온보정 공급량'으로 교체"],
                    horizontal=False, key="corr_mode")
    if len(sel) < 3 or "공급량" not in sel:
        st.info("'공급량'을 포함해 변수를 3개 이상 선택하세요.")
        return
    if mode.startswith("원값"):
        data = df[sel].copy()
        st.caption("⚠️ 원값끼리의 상관은 '둘 다 시간에 따라 늘거나 줄기만 해도' 높게 나옵니다. 아래 YoY·기온제거 형태와 함께 보세요.")
    elif mode.startswith("전년동월"):
        data = yoy_mixed(df, sel)[sel]
        st.caption("각 변수를 전년 같은 달과 비교한 변화(온도·순이동·유효일수는 차이, 나머지는 증감률 %)로 계산합니다. 추세가 제거되어 '같이 변하는지'를 봅니다.")
    else:
        if "기온보정공급량" not in df.columns:
            st.info("평균기온 데이터가 부족해 기온보정 공급량을 만들 수 없습니다.")
            return
        data = df[sel].copy()
        data["공급량"] = df["기온보정공급량"]
        st.caption("공급량 대신 기온 영향을 제거한 '기온보정 공급량'을 사용합니다. 기온 열과의 상관은 0에 가까워야 정상입니다.")
    corr = data.corr(method=method.lower(), min_periods=12)
    st.plotly_chart(_corr_heatmap(corr), use_container_width=True, config=PLOT_CFG, key="corr_heatmap")
    if mode.startswith("원값") and {"평균기온", "전월평균기온"} <= set(corr.columns):
        r0, r1 = float(corr.loc["공급량", "평균기온"]), float(corr.loc["공급량", "전월평균기온"])
        if abs(r1) > abs(r0) + 0.03:
            st.info("**기온 상관이 생각보다 낮게 나오는 이유**\n\n"
                    f"- 같은 달 평균기온과의 상관은 {r0:+.2f}입니다.\n\n"
                    f"- 전월 평균기온과는 {r1:+.2f}로 훨씬 높습니다.\n\n"
                    "- 판매량은 검침(청구) 기준이라, 사용한 시기가 한 달쯤 앞서 있기 때문입니다.\n\n"
                    "- 그래서 가장 추운 1월이 아니라 2월에 판매량이 가장 큽니다.\n\n"
                    "- 3월과 11월은 기온이 비슷한데, 3월은 겨울 사용분이 반영돼 판매량이 훨씬 큽니다.\n\n"
                    "- 이 때문에 같은 달 기온만 쓰면 상관이 낮아 보입니다. 아래 분석은 전월 기온을 기본으로 씁니다.")

    rank = pd.DataFrame({"상관계수 r": corr["공급량"]}).drop(index="공급량").dropna()
    rank["표본(개월)"] = [int(data[["공급량", c]].dropna().shape[0]) for c in rank.index]
    rank = rank.reindex(rank["상관계수 r"].abs().sort_values(ascending=False).index)
    st.markdown("**공급량과의 상관 순위 (|r| 큰 순)**")
    st.dataframe(rank.style.format({"상관계수 r": "{:+.3f}", "표본(개월)": "{:,.0f}"}), use_container_width=True)

    lines = []
    if len(rank):
        lines.append("공급량과 상관이 큰 순서: " + ", ".join(f"{k}({v:+.2f})" for k, v in rank["상관계수 r"].head(3).items()))
    if "총인구수" in corr.columns and "세대수" in corr.columns and not np.isnan(corr.loc["총인구수", "세대수"]):
        v = corr.loc["총인구수", "세대수"]
        if abs(v) >= 0.9:
            lines.append(f"총인구수와 세대수의 상관이 {v:+.2f}로 매우 높아, 둘 중 어느 쪽이 공급량에 영향을 주는지 이 표만으로는 구분하기 어렵습니다 (세대당 인구 변수 또는 회귀 탭 참고).")
    if lines:
        st.info("**해석**\n\n" + "\n\n".join("- " + s for s in lines))


def _tab_temp(df, fit):
    if fit is None or "기온보정공급량" not in df.columns:
        st.info("평균기온과 공급량이 24개월 이상 있어야 기온 영향을 분리할 수 있습니다.")
        return
    st.caption("기온→공급량 관계를 3차 다항식으로 적합한 뒤, 매달 실제기온 효과를 빼고 '평년 기온일 때의 효과'를 더해 기온 영향을 걷어낸 값(기온보정 공급량)을 만듭니다.")
    c1, c2 = st.columns([1, 1])
    with c1:
        Tc = fit.get("T", "평균기온")
        m = df[[Tc, "공급량"]].dropna()
        xx = np.linspace(m[Tc].min(), m[Tc].max(), 200)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=m[Tc], y=m["공급량"], mode="markers", name="월별 관측",
                                 marker=dict(size=6, opacity=0.6, color="#2f6fa8")))
        fig.add_trace(go.Scatter(x=xx, y=np.polyval(fit["coef"], xx), mode="lines", name="Poly-3",
                                 line=dict(color="#e8501a", width=3)))
        fig.update_layout(height=400, title=dict(text=f"{'전월 ' if Tc == '전월평균기온' else ''}월평균기온 vs 공급량 (R²={fit['r2']:.3f}, n={fit['n']})", font=dict(size=14)),
                          xaxis_title=("전월 " if Tc == "전월평균기온" else "") + "월평균기온(℃)", yaxis_title="공급량(GJ)", margin=dict(t=50, b=10),
                          legend=dict(orientation="h", y=-0.2))
        fig.update_yaxes(tickformat=",")
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG, key="corr_temp_fit")
    a = annual_table(df)
    with c2:
        if len(a) < 2 or "기온보정공급량" not in a.columns:
            st.info("12개월이 모두 있는 연도가 2개 이상 필요합니다.")
        else:
            figa = go.Figure()
            figa.add_trace(go.Scatter(x=a.index, y=a["공급량"] / 1e6, mode="lines+markers+text", name="실제",
                                      text=[f"{v / 1e6:.2f}" for v in a["공급량"]], textposition="top center",
                                      line=dict(color="black", width=3)))
            figa.add_trace(go.Scatter(x=a.index, y=a["기온보정공급량"] / 1e6, mode="lines+markers+text", name="기온보정",
                                      text=[f"{v / 1e6:.2f}" for v in a["기온보정공급량"]], textposition="bottom center",
                                      line=dict(color="#2563eb", width=3, dash="dash")))
            figa.update_layout(height=400, title=dict(text="연간 공급량: 실제 vs 기온보정 (백만GJ)", font=dict(size=14)),
                               margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.2))
            figa.update_xaxes(dtick=1, tickformat="d")
            figa.update_yaxes(tickformat=",.2f")
            st.plotly_chart(figa, use_container_width=True, config=PLOT_CFG, key="corr_temp_annual")
    if len(a) >= 2 and "기온보정공급량" in a.columns:
        y0, y1 = int(a.index[0]), int(a.index[-1])
        k1, k2, k3 = st.columns(3)
        k1.metric(f"{y0}→{y1}년 실제 공급량", f"{a['공급량'].iloc[-1] / a['공급량'].iloc[0] - 1:+.1%}",
                  f"연평균 {cagr(a['공급량'].iloc[0], a['공급량'].iloc[-1], y1 - y0):+.2%}")
        k2.metric(f"{y0}→{y1}년 기온보정 공급량", f"{a['기온보정공급량'].iloc[-1] / a['기온보정공급량'].iloc[0] - 1:+.1%}",
                  f"연평균 {cagr(a['기온보정공급량'].iloc[0], a['기온보정공급량'].iloc[-1], y1 - y0):+.2%}")
        if "평균기온" in a.columns:
            sl = np.polyfit(a.index.values.astype(float), a["평균기온"].values, 1)[0]
            k3.metric("연평균기온 추세", f"{sl:+.3f} ℃/년")
        t = a[[c for c in ["평균기온", "공급량", "기온보정공급량"] if c in a.columns]].copy()
        t["실제 증감률"] = t["공급량"].pct_change()
        t["보정 증감률"] = t["기온보정공급량"].pct_change()
        t.index = [f"{i}년" for i in t.index]
        st.dataframe(t.style.format({"평균기온": "{:.2f}", "공급량": "{:,.0f}", "기온보정공급량": "{:,.0f}",
                                     "실제 증감률": "{:+.2%}", "보정 증감률": "{:+.2%}"}, na_rep=""),
                     use_container_width=True)
        st.caption("공급량 단위 GJ. 연간 값은 12개월이 모두 있는 연도만 사용합니다. 기온보정은 '기온→공급량' 관계가 분석 기간 동안 같다고 가정한 값입니다.")


def _tab_household(df, fit):
    need = [c for c in ["총인구수", "세대수"] if c not in avail_cols(df, [c])]
    if need:
        st.info("요인 시트에 " + ", ".join(need) + " 데이터가 채워지면 분석이 표시됩니다.")
        return
    a = annual_table(df)
    if len(a) < 3:
        st.info("12개월이 모두 있는 연도가 3개 이상 필요합니다.")
        return
    y0, y1 = int(a.index[0]), int(a.index[-1])

    def chg(c):
        return a[c].iloc[-1] / a[c].iloc[0] - 1 if c in a.columns and a[c].iloc[0] else np.nan

    st.markdown("#### ① 연도별 지표 (기준연도=100 지수)")
    idx_cols = [c for c in ["총인구수", "세대수", "세대당인구", "공급량", "기온보정공급량", "세대당기온보정공급량(MJ)"]
                if c in a.columns and a[c].notna().all()]
    colors = {"총인구수": "#9ca3af", "세대수": "#16a34a", "세대당인구": "#a855f7", "공급량": "#111827",
              "기온보정공급량": "#1a73e8", "세대당기온보정공급량(MJ)": "#f59e0b"}
    hi = [c for c in ("기온보정공급량", "공급량") if c in idx_cols]       # 강조선
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.index, y=[100] * len(a), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    for c in sorted(idx_cols, key=lambda z: z != "기온보정공급량"):      # 면적 채움이 기준선(100)까지 가도록 강조선을 먼저
        y = a[c] / a[c].iloc[0] * 100
        nm = c.replace("(MJ)", "")
        is_main = c == "기온보정공급량"
        is_hi = c in hi
        kw = dict(x=a.index, y=y, name=nm, line=dict(color=colors.get(c), width=4 if is_main else (3 if is_hi else 2),
                                                      shape="spline", smoothing=0.7,
                                                      dash="dot" if c == "공급량" else "solid"),
                  hovertemplate="%{x}년 %{y:.1f}<extra>" + nm + "</extra>")
        if is_main:
            kw.update(mode="lines+markers", fill="tonexty", fillcolor="rgba(26,115,232,0.08)",
                      marker=dict(size=8, color=colors[c], line=dict(color="white", width=1.5)))
        else:
            kw.update(mode="lines", opacity=1.0 if is_hi else 0.85)
        fig.add_trace(go.Scatter(**kw))
        fig.add_annotation(x=a.index[-1], y=float(y.iloc[-1]), text=f"<b>{y.iloc[-1]:.0f}</b>", showarrow=False, xanchor="left",
                           xshift=8, yshift=-9 if c == "공급량" else 0, font=dict(size=12, color=colors.get(c)))
    fig.add_hline(y=100, line_color="#d1d5db", line_width=1, line_dash="dot")
    fig.update_layout(height=440, margin=dict(t=50, b=10, l=60, r=40), plot_bgcolor="white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0, xanchor="left", font=dict(size=12)),
                      yaxis_title=f"{y0}년=100", font=dict(family="sans-serif"))
    fig.update_xaxes(dtick=1, tickformat="d", showgrid=False, linecolor="#e5e7eb", range=[y0 - 0.3, y1 + 0.6])
    fig.update_yaxes(gridcolor="#eef0f3", zeroline=False)
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG, key="corr_hh_index")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("총인구수", f"{chg('총인구수'):+.1%}", f"연평균 {cagr(a['총인구수'].iloc[0], a['총인구수'].iloc[-1], y1 - y0):+.2%}")
    m2.metric("세대수", f"{chg('세대수'):+.1%}", f"연평균 {cagr(a['세대수'].iloc[0], a['세대수'].iloc[-1], y1 - y0):+.2%}")
    m3.metric("세대당 인구", f"{chg('세대당인구'):+.1%}")
    if "기온보정공급량" in a.columns:
        m4.metric("기온보정 공급량", f"{chg('기온보정공급량'):+.1%}",
                  f"연평균 {cagr(a['기온보정공급량'].iloc[0], a['기온보정공급량'].iloc[-1], y1 - y0):+.2%}")
    st.caption(f"{y0}년 → {y1}년 변화. 인구·세대수는 연평균, 공급량은 연합계(GJ).")
    checks = [("총인구수가 줄었다", chg("총인구수") < 0), ("세대수가 늘었다", chg("세대수") > 0),
              ("세대당 인구가 줄었다", chg("세대당인구") < 0)]
    if "기온보정공급량" in a.columns:
        checks.append(("기온보정 공급량이 늘었다", chg("기온보정공급량") > 0))
    st.markdown("**가설 패턴 점검 (데이터가 말하는 것)**\n\n" + "\n".join(f"- {'✅' if ok else '⬜'} {t}" for t, ok in checks))
    st.caption("패턴이 맞아도 '인과'가 증명되는 것은 아닙니다. 아래 ②기저 사용량, ③회귀(기온 통제)에서 한 번 더 확인합니다.")

    with st.expander("📋 연도별 표", expanded=False):
        t = a.copy()
        t.index = [f"{i}년" for i in t.index]
        fm = {c: "{:,.0f}" for c in t.columns}
        fm.update({"평균기온": "{:.2f}", "세대당인구": "{:.3f}", "소비자물가지수": "{:,.2f}"})
        st.dataframe(t.style.format(fm, na_rep=""), use_container_width=True)

    # ② 기저(비난방) 월 분석
    st.markdown("---")
    st.markdown("#### ② 기저 사용량: 기온 영향이 거의 없는 달의 공급량 vs 세대수")
    if "평균기온" not in df.columns:
        st.info("평균기온 데이터가 필요합니다.")
    else:
        tmin = st.slider("기저월 기준: 월평균기온이 이 값 이상인 달 (℃)", 15.0, 27.0, 22.0, 0.5, key="corr_base_t",
                         help="난방이 거의 없는 여름철 달만 골라, 취사 등 '기저 사용량'을 봅니다.")
        b = df[df["평균기온"] >= tmin].copy()
        if "세대수" in b.columns:
            b["세대당(MJ)"] = b["공급량"] * 1000.0 / b["세대수"]
        gb = b.groupby("연").agg(월수=("공급량", "count"), 공급량=("공급량", "mean"),
                                 세대수=("세대수", "mean"), **({"세대당MJ": ("세대당(MJ)", "mean")} if "세대당(MJ)" in b.columns else {}))
        gb = gb[gb["월수"] >= 2]
        months_used = sorted(b["월"].unique().tolist())
        if len(gb) < 4:
            st.info("기저월이 2개월 이상 있는 연도가 4개 이상 필요합니다. 기준온도를 낮춰 보세요.")
        else:
            st.caption(f"기저월로 잡힌 달: {', '.join(str(m) + '월' for m in months_used)} · 연도별 월평균 공급량 사용")
            cc1, cc2 = st.columns(2)
            figb, rb, sb, _, nb = _scatter_fit(gb["세대수"].values, gb["공급량"].values, [f"{y}" for y in gb.index],
                                               "세대수(연평균)", "기저월 월평균 공급량(GJ)", "세대수 vs 기저월 공급량")
            cc1.plotly_chart(figb, use_container_width=True, config=PLOT_CFG, key="corr_base_sc")
            if "세대당MJ" in gb.columns:
                figc = go.Figure(go.Scatter(x=gb.index, y=gb["세대당MJ"], mode="lines+markers", line=dict(color="#e8501a", width=3)))
                figc.update_layout(height=400, title=dict(text="기저월 세대당 공급량 (MJ/세대·월)", font=dict(size=14)),
                                   margin=dict(t=50, b=10))
                figc.update_xaxes(dtick=1, tickformat="d")
                figc.update_yaxes(tickformat=",.0f")
                cc2.plotly_chart(figc, use_container_width=True, config=PLOT_CFG, key="corr_base_hh")
            if not np.isnan(rb):
                st.info(f"기저월 공급량과 세대수의 상관 r = **{rb:+.2f}** (n={nb}년). 세대 1만 증가당 기저월 월 공급량 약 **{sb * 1e4:+,.0f} GJ**."
                        + (" 세대당 기저 사용량(오른쪽)이 평평하면 '세대수 증가가 기저 사용량을 키운다'는 가설과 맞습니다." if "세대당MJ" in gb.columns else ""))

    # ③ 회귀
    st.markdown("---")
    st.markdown("#### ③ 회귀: 기온을 통제해도 세대수(또는 인구)가 공급량을 설명하는가")
    if "평균기온" not in df.columns:
        st.info("평균기온 데이터가 필요합니다.")
        return
    extra_cand = avail_cols(df, ["세대수", "총인구수", "세대당인구", "청구전", "신규입주세대", "소비자물가지수", "유효일수"])
    extras = st.multiselect("기온 외 설명변수", extra_cand, default=["세대수"] if "세대수" in extra_cand else [], key="corr_reg_vars")
    if not extras:
        st.info("설명변수를 1개 이상 선택하세요.")
        return
    d = df[["공급량", "평균기온"] + extras].dropna()
    if len(d) < 24:
        st.info("선택한 변수가 모두 있는 달이 24개월 이상 필요합니다.")
        return
    center = float(d["평균기온"].mean())
    Xt = temp_design(d["평균기온"].values, center)
    base_fit = ols_fit(d["공급량"].values, Xt, ["기온", "기온²", "기온³"])
    full_fit = ols_fit(d["공급량"].values, np.column_stack([Xt, d[extras].values]), ["기온", "기온²", "기온³"] + extras)
    if base_fit is None or full_fit is None:
        st.info("회귀를 계산할 데이터가 부족합니다.")
        return
    st.markdown(f"**(가) 수준 회귀** — 공급량(GJ) = 기온 3차식 + {' + '.join(extras)}  · n={full_fit['n']}개월")
    r1, r2c, r3 = st.columns(3)
    r1.metric("기온만 R²", f"{base_fit['r2']:.4f}")
    r2c.metric("기온 + 선택 변수 R²", f"{full_fit['r2']:.4f}", f"{full_fit['r2'] - base_fit['r2']:+.4f}")
    r3.metric("수정 R²", f"{full_fit['adj_r2']:.4f}")
    show_reg_table(full_fit)
    if "세대수" in extras:
        j = full_fit["names"].index("세대수")
        st.info(f"세대수 계수 {full_fit['coef'][j]:+.4f} GJ/세대 → 같은 기온에서 세대수 **1만 세대 증가당 월 공급량 {full_fit['coef'][j] * 1e4:+,.0f} GJ** (p={full_fit['p'][j]:.4f}).")
    st.caption("월별 시계열이라 오차가 서로 닮아(자기상관) p값이 실제보다 좋게 나올 수 있습니다. 부호와 크기, 아래 (나) 결과를 같이 보세요.")

    st.markdown("**(나) 전년동월 대비 회귀** — 공급량 YoY(%) = 기온 YoY 차이(℃) + 선택 변수의 YoY (추세 제거)")
    yo = yoy_mixed(df, ["공급량", "평균기온"] + extras)
    dy = yo[["공급량", "평균기온"] + extras].dropna()
    if len(dy) < 24:
        st.info("YoY 계산이 가능한 달이 24개월 이상 필요합니다 (전년 같은 달 데이터가 있어야 함).")
        return
    names_y = ["Δ평균기온(℃)"] + [f"{c} YoY" + ("(차이)" if c in DIFF_COLS else "(%)") for c in extras]
    fy = ols_fit(dy["공급량"].values, dy[["평균기온"] + extras].values, names_y)
    if fy is None:
        st.info("YoY 회귀를 계산할 데이터가 부족합니다.")
        return
    q1, q2 = st.columns(2)
    q1.metric("R²", f"{fy['r2']:.4f}")
    q2.metric("표본", f"{fy['n']}개월")
    show_reg_table(fy)
    if "세대수" in extras:
        j = fy["names"].index("세대수 YoY(%)")
        st.info(f"세대수가 전년보다 1%p 더 늘면 공급량 증감률이 **{fy['coef'][j]:+.2f}%p** 달라집니다 (기온 변화 통제, p={fy['p'][j]:.4f}).")


def _tab_new_supply(df):
    st.caption("신축 아파트 입주(세대 수)가 세대수 증가와 가정용 공급량 증가로 이어지는지 연 단위로 확인합니다. 요인 시트에 '신규입주세대' 열을 추가하면 자동으로 사용합니다.")
    a = annual_table(df)
    if "세대수" not in a.columns or len(a) < 4:
        st.info("세대수 데이터가 있는 연도가 4개 이상 필요합니다. 요인 시트의 세대수 열을 채워 주세요.")
        return
    has_col = "신규입주세대" in a.columns and a["신규입주세대"].notna().sum() >= 4
    years = [int(y) for y in a.index]
    if has_col:
        new = a["신규입주세대"].copy()
        st.success("요인 시트의 '신규입주세대' 열을 사용합니다.")
    else:
        st.warning("요인 시트에 '신규입주세대' 데이터가 없습니다. 아래 표에 연도별 신규 입주 세대 수를 직접 입력해 임시로 분석할 수 있습니다 (시트에 열을 추가하면 이 표는 사라집니다).")
        seed = st.session_state.get("corr_new_seed")
        if seed is None or list(seed["연"]) != years:
            seed = pd.DataFrame({"연": years, "신규입주세대": [np.nan] * len(years)})
        ed = st.data_editor(seed, hide_index=True, use_container_width=True, disabled=["연"], key="corr_new_editor",
                            column_config={"신규입주세대": st.column_config.NumberColumn("신규 입주 세대 수", min_value=0, step=100, format="%d")})
        st.session_state["corr_new_seed"] = ed
        new = pd.Series(ed["신규입주세대"].values.astype(float), index=ed["연"].astype(int).values)
    lag = st.radio("입주 후 반영 시차", [0, 1], horizontal=True, key="corr_new_lag",
                   format_func=lambda v: "당해 연도 반영" if v == 0 else "입주 다음 해에 반영 (1년 지연)")
    dh = a["세대수"].diff()                                       # 세대수 연간 증감 (연평균 기준)
    dsup = a["기온보정공급량"].diff() if "기온보정공급량" in a.columns else a["공급량"].diff()
    newx = new.reindex(a.index).shift(lag)
    tab = pd.DataFrame({"신규입주세대": newx, "세대수 증감": dh, "공급량 증감": dsup}).dropna()
    if len(tab) < 4:
        st.info("신규 입주 세대 수를 4개 연도 이상 입력(또는 시트에 기재)하면 분석이 표시됩니다.")
        return
    sup_label = "기온보정 공급량 증감(GJ)" if "기온보정공급량" in a.columns else "공급량 증감(GJ)"
    c1, c2 = st.columns(2)
    f1, r_a, s_a, _, n_a = _scatter_fit(tab["신규입주세대"].values, tab["세대수 증감"].values, [str(y) for y in tab.index],
                                        "신규 입주 세대 수", "세대수 증감(전년 대비)", "신규 입주 vs 세대수 증가")
    f2, r_b, s_b, _, n_b = _scatter_fit(tab["신규입주세대"].values, tab["공급량 증감"].values, [str(y) for y in tab.index],
                                        "신규 입주 세대 수", sup_label, "신규 입주 vs 공급량 증가")
    c1.plotly_chart(f1, use_container_width=True, config=PLOT_CFG, key="corr_new_sc1")
    c2.plotly_chart(f2, use_container_width=True, config=PLOT_CFG, key="corr_new_sc2")
    k1, k2, k3 = st.columns(3)
    k1.metric("입주 ↔ 세대수 증가 r", f"{r_a:+.2f}", f"n={n_a}")
    k2.metric(f"입주 ↔ {sup_label.split(' ')[0]} 증가 r", f"{r_b:+.2f}", f"n={n_b}")
    ratio = float((tab["세대수 증감"] / tab["신규입주세대"].replace(0, np.nan)).mean())
    k3.metric("세대수 증가 ÷ 신규 입주 (평균)", f"{ratio:.2f}")
    if not np.isnan(s_b):
        st.info(f"신규 입주 1만 세대당 {sup_label.split(' ')[0]}이 약 **{s_b * 1e4:+,.0f} GJ** 늘어나는 관계입니다 (연 {n_b}개 점, 단순 직선).")
    st.caption("연 단위라 표본이 적어(대개 10~20개) 참고용입니다. 세대수 증가 ÷ 신규 입주가 1에 가까우면 세대수 증가가 신축 입주로 설명된다는 뜻입니다.")


# ─────────────────────────────────────────────────────────
# 5. 기온이 같다면, 세대수가 얼마나 늘어야 가정용 공급량이 늘까?  (상관도 분석 화면 하단)
#   공급량 = 세대수 × 세대당 사용량.  기온을 같게 맞추면 '세대수 늘어남'과 '세대당 사용량 줄어듦'의 줄다리기만 남는다.
#   ① ln(세대당 사용량) = 달별 기본값(12개월) + 기온편차 효과(난방기·간절기·여름 따로) + b·연수
#        기온편차 = 그 달 기온 − 같은 달의 평년 기온  → '같은 달끼리' 비교하므로 계절 차이가 섞이지 않는다
#        b = 기온이 같을 때 세대당 사용량의 연 변화율
#   ② 손익분기 세대수 증가율 = 1/(1+b) − 1   (이만큼 세대가 늘어야 총 공급량이 제자리)
# ─────────────────────────────────────────────────────────
TEMP_GROUPS = (("난방기(12~3월)", (12, 1, 2, 3)), ("간절기(4·5·10·11월)", (4, 5, 10, 11)), ("여름(6~9월)", (6, 7, 8, 9)))


def fit_per_household(df, start_year=None):
    need = ["공급량", "평균기온", "세대수", "연", "월"]
    if any(c not in df.columns for c in need):
        return None
    d = df.dropna(subset=need).copy()
    d = d[(d["공급량"] > 0) & (d["세대수"] > 0)]
    if start_year is not None:
        d = d[d["연"] >= start_year]
    d = d.reset_index(drop=True)
    if len(d) < 36 or d["월"].nunique() < 12:
        return None
    d["y"] = np.log(d["공급량"] * 1000.0 / d["세대수"])           # ln(MJ/세대·월)
    d["t"] = d["연"] + (d["월"] - 1) / 12.0
    t_ref = float(d["t"].max())
    clim = d.groupby("월")["평균기온"].mean().reindex(range(1, 13))
    d["an"] = d["평균기온"] - d["월"].map(clim)
    dums = np.column_stack([(d["월"] == k).astype(float).values for k in range(2, 13)])
    grp = np.column_stack([np.where(d["월"].isin(ms), d["an"], 0.0) for _, ms in TEMP_GROUPS])
    X = np.column_stack([dums, grp, (d["t"] - t_ref).values])
    names = [f"{k}월" for k in range(2, 13)] + [f"기온편차:{g}" for g, _ in TEMP_GROUPS] + ["연수"]
    f = ols_fit(d["y"].values, X, names)
    if f is None:
        return None
    return dict(fit=f, t_ref=t_ref, data=d, clim=clim)


def _month_base(f):
    """달별 기본값 ln(MJ/세대·월), 마지막 시점·평년 기온 기준 (1월=절편, 나머지=절편+더미)"""
    c = f["coef"]
    return np.array([c[0]] + [c[0] + c[k - 1] for k in range(2, 13)])


def _grp_slope(f):
    c = f["coef"]
    s = {}
    for gi, (_, ms) in enumerate(TEMP_GROUPS):
        for mth in ms:
            s[mth] = float(c[12 + gi])
    return pd.Series(s).reindex(range(1, 13))


# ── 신규세대(신축 아파트) 사용량: 공동주택 대시보드와 같은 BigQuery 자료 ──────────────
BQ_PROJECT = "dse-marketing"
BQ_DATASET = f"{BQ_PROJECT}.sales"
NEW_HH_PRODUCTS = ("개별난방용", "취사난방용")      # 대시보드 기본 용도
NEW_HH_CATEGORY = "가스요금"                         # 대시보드 기본 요금 구분
NEW_HH_YEARS = (10, 5)                               # 대시보드 '준공 최근 10년' 예시와 맞춤 (기본 10년)
# BigQuery에 연결하지 못할 때 쓰는 저장값 (2026-10 기준 최근12개월, 12개월이 모두 있는 단지, 준공연도 구간별 합산)
NEW_HH_SNAPSHOT = {"last_month": "2026-10", "cohorts": [      # (준공 시작연도, 준공 끝연도, 단지수, 세대수, 세대당 사용량 MJ/년)
    (2022, 2026, 204, 100816, 18923.0), (2017, 2021, 205, 89029, 21680.0), (0, 2016, 2137, 448575, 25213.0)]}


@st.cache_data(show_spinner=False, ttl=3600)
def load_apt_ttm_usage():
    """단지별 최근12개월 사용량(MJ)·세대수(월평균 계량기 수)·준공연도. 12개월이 모두 있는 단지만."""
    from google.cloud import bigquery
    from google.oauth2 import service_account
    client = None
    try:
        if "gcp_service_account" in st.secrets:
            creds = service_account.Credentials.from_service_account_info(dict(st.secrets["gcp_service_account"]))
            client = bigquery.Client(credentials=creds, project=BQ_PROJECT)
    except Exception:
        client = None
    if client is None:
        client = bigquery.Client(project=BQ_PROJECT)
    prods = ", ".join(f"'{x}'" for x in NEW_HH_PRODUCTS)
    sql = f"""
    WITH f AS (
      SELECT apartment_code, DATE_TRUNC(DATE(sales_ym), MONTH) ym, SUM(usage_mj) mj, SUM(metered_row_cnt) cnt
      FROM `{BQ_DATASET}.pbi_fact_residential_apt`
      WHERE metered_row_cnt > 0 AND usage_m3 IS NOT NULL AND category = '{NEW_HH_CATEGORY}' AND product_name IN ({prods})
      GROUP BY 1, 2),
    last AS (SELECT MAX(ym) mx FROM f),
    t AS (
      SELECT f.apartment_code, SUM(mj) mj, SUM(cnt) / 12 hh, COUNT(*) n
      FROM f, last WHERE f.ym > DATE_SUB(last.mx, INTERVAL 12 MONTH)
      GROUP BY 1 HAVING n >= 12),
    b AS (SELECT apartment_code, ANY_VALUE(built_year) built FROM `{BQ_DATASET}.pbi_ref_apt_built_year` GROUP BY 1)
    SELECT t.apartment_code, SAFE_CAST(b.built AS INT64) built_year, t.mj, t.hh,
           FORMAT_DATE('%Y-%m', (SELECT mx FROM last)) last_month
    FROM t
    JOIN (SELECT DISTINCT apartment_code FROM `{BQ_DATASET}.pbi_dim_apartment`) d USING (apartment_code)
    LEFT JOIN b USING (apartment_code)
    """
    df = client.query(sql).to_dataframe()
    df["mj"] = pd.to_numeric(df["mj"], errors="coerce")
    df["hh"] = pd.to_numeric(df["hh"], errors="coerce")
    df["built_year"] = pd.to_numeric(df["built_year"], errors="coerce")
    return df.dropna(subset=["built_year", "mj", "hh"])


# ── 공동주택(아파트) 월별 사용량: 공동주택 대시보드와 같은 BigQuery 자료 ──────────────
# BigQuery에 연결하지 못할 때 쓰는 저장값 (2021-01~2026-10, 개별난방용+취사난방용, 가스요금, 계량기 수=세대수, 사용량 GJ)
APT_MONTHLY_SNAPSHOT = {
    "last_month": "2026-10",
    "hh": [522389, 525167, 521917, 521572, 522865, 523747, 525226, 526039, 526805, 529424, 531745, 535117, 540588, 544751, 541776, 543185, 544219, 545605, 546851, 548835, 550175, 552193, 554179, 557614, 561958, 566034, 563381, 564280, 565809, 568622, 570776, 572415, 574894, 578898, 581155, 587305, 596181, 601226, 595937, 597414, 599547, 602314, 604261, 606188, 606607, 610031, 612749, 616281, 623650, 631783, 624905, 624367, 624876, 625992, 625715, 627244, 628467, 630538, 632383, 635717, 642749, 648716, 642073, 641256, 641599, 642520, 643624, 644401, 645781, 649482],
    "gj": [2835237, 3046032, 2210240, 1677952, 1064155, 677371, 450430, 368628, 340801, 424075, 839481, 1663077, 2683318, 3046450, 2609635, 1848833, 948562, 579243, 397781, 288218, 291573, 410657, 817600, 1420421, 2995420, 2970476, 2180668, 1364857, 879899, 587101, 397570, 353093, 305056, 367529, 700048, 1643814, 2629342, 2843344, 2305600, 1910394, 872145, 609123, 429792, 376906, 316422, 350670, 652600, 1400431, 2699521, 3077971, 2795058, 1815470, 989824, 664600, 424131, 339041, 301634, 341875, 685237, 1529471, 2715830, 3228447, 2420866, 1793929, 910511, 570141, 412161, 325168, 262330, 342621]}


@st.cache_data(show_spinner=False, ttl=3600)
def load_apt_monthly():
    """월별 공동주택 전체 사용량(GJ)과 세대수(계량기 수). 대시보드와 같은 조건."""
    from google.cloud import bigquery
    from google.oauth2 import service_account
    client = None
    try:
        if "gcp_service_account" in st.secrets:
            creds = service_account.Credentials.from_service_account_info(dict(st.secrets["gcp_service_account"]))
            client = bigquery.Client(credentials=creds, project=BQ_PROJECT)
    except Exception:
        client = None
    if client is None:
        client = bigquery.Client(project=BQ_PROJECT)
    prods = ", ".join(f"'{x}'" for x in NEW_HH_PRODUCTS)
    sql = f"""
    WITH f AS (
      SELECT apartment_code, DATE_TRUNC(DATE(sales_ym), MONTH) ym, SUM(usage_mj) mj, SUM(metered_row_cnt) cnt
      FROM `{BQ_DATASET}.pbi_fact_residential_apt`
      WHERE metered_row_cnt > 0 AND usage_m3 IS NOT NULL AND category = '{NEW_HH_CATEGORY}' AND product_name IN ({prods})
      GROUP BY 1, 2)
    SELECT FORMAT_DATE('%Y-%m', f.ym) ym, SUM(f.cnt) hh, SUM(f.mj) / 1000 gj
    FROM f JOIN (SELECT DISTINCT apartment_code FROM `{BQ_DATASET}.pbi_dim_apartment`) d USING (apartment_code)
    GROUP BY 1 ORDER BY 1
    """
    df = client.query(sql).to_dataframe()
    df["hh"] = pd.to_numeric(df["hh"], errors="coerce")
    df["gj"] = pd.to_numeric(df["gj"], errors="coerce")
    return df.dropna()


def get_apt_monthly():
    """(연·월·공급량(GJ)·세대수 표, 실시간 여부, 오류 문구)"""
    live, err = True, ""
    try:
        raw = load_apt_monthly()
        if raw.empty or len(raw) < 36:
            raise ValueError("자료 부족")
    except Exception as e:
        snap = APT_MONTHLY_SNAPSHOT
        ym = pd.period_range("2021-01", periods=len(snap["hh"]), freq="M").astype(str)
        raw = pd.DataFrame({"ym": ym, "hh": snap["hh"], "gj": snap["gj"]})
        live, err = False, str(e)[:80]
    out = pd.DataFrame({"연": raw["ym"].str[:4].astype(int), "월": raw["ym"].str[5:7].astype(int),
                        "공급량": raw["gj"].astype(float), "세대수": raw["hh"].astype(float)})
    return out.reset_index(drop=True), live, err


def get_new_hh_stats(n_years):
    """준공 최근 n_years년 단지(=신규세대)의 세대당 연 사용량과 '전체 아파트 평균 대비 비율'.
       BigQuery를 읽을 수 있으면 실시간 값, 아니면 저장값."""
    try:
        d = load_apt_ttm_usage()
        if d.empty:
            raise ValueError("빈 결과")
        last = str(d["last_month"].iloc[0]) if "last_month" in d.columns else ""
        ly = int(last[:4]) if last else int(pd.Timestamp.today().year)
        new = d[d["built_year"] >= ly - n_years + 1]
        if new.empty:
            raise ValueError("해당 준공 기간 단지 없음")
        return dict(apts=int(len(new)), hh=float(new["hh"].sum()), mj=float(new["mj"].sum() / new["hh"].sum()),
                    all_apts=int(len(d)), all_hh=float(d["hh"].sum()), all_mj=float(d["mj"].sum() / d["hh"].sum()),
                    last=last, y0=ly - n_years + 1, y1=ly, live=True, err="")
    except Exception as e:
        snap = NEW_HH_SNAPSHOT
        ly = int(snap["last_month"][:4])
        y0 = ly - n_years + 1
        rows = [c for c in snap["cohorts"] if c[0] >= y0]
        if not rows:
            rows = [snap["cohorts"][0]]
        hh = sum(r[3] for r in rows)
        mj = sum(r[3] * r[4] for r in rows) / hh
        all_hh = sum(r[3] for r in snap["cohorts"])
        all_mj = sum(r[3] * r[4] for r in snap["cohorts"]) / all_hh
        return dict(apts=sum(r[2] for r in rows), hh=float(hh), mj=float(mj), all_apts=sum(r[2] for r in snap["cohorts"]),
                    all_hh=float(all_hh), all_mj=float(all_mj), last=snap["last_month"], y0=y0, y1=ly, live=False,
                    err=str(e)[:80])


def _say(*sents):
    """설명은 한 줄에 한 문장씩"""
    st.caption("\n\n".join(sents))


def render_same_temp_section(df0, target):
    st.markdown("---")
    st.header("🎯 기온이 같다면, 신규 세대가 얼마나 늘어야 가정용 공급량이 늘까?")
    if "평균기온" not in df0.columns:
        st.info("이 분석에는 평균기온이 필요합니다.")
        return
    bc1, bc2 = st.columns(2)
    with bc1:
        basis = st.radio("분석 기준 (사용량·세대수 자료)",
                         ["공동주택 (BigQuery 월별, 2021~) — 추천", "대구 전체 가정용 (요인 시트, 2017~)"],
                         key="st_basis", help="대부분이 공동주택이라 기본은 공동주택입니다. 신규세대 사용량도 같은 자료라 기준이 맞습니다.")
    with bc2:
        lag_pick = st.radio("기온 기준", ["전월 기온 (검침 시차 반영) — 추천", "같은 달 기온"], key="st_lag",
                            help="판매량은 검침 기준이라 전월 기온을 따라 움직입니다. (상관 매트릭스 참고)")
    apt_mode = basis.startswith("공동주택")
    use_lag = lag_pick.startswith("전월") and "전월평균기온" in df0.columns
    Tcol = "전월평균기온" if use_lag else "평균기온"
    apt_live, apt_err = True, ""
    if apt_mode:
        apt, apt_live, apt_err = get_apt_monthly()
        df = apt.merge(df0[["연", "월", Tcol]].rename(columns={Tcol: "평균기온"}), on=["연", "월"], how="inner")
    else:
        if target == TARGET_SHEET:
            st.warning("지금 선택한 공급량은 '전 용도 합계'라서 가정용 분석에는 맞지 않습니다.\n\n위 '분석 대상 공급량'을 개별난방 판매량 또는 가정용으로 바꿔 보세요.")
        if any(c not in df0.columns for c in ["공급량", "세대수"]):
            st.info("이 분석에는 공급량·세대수가 필요합니다.")
            return
        df = df0[["연", "월", "공급량", "세대수"]].copy()
        df["평균기온"] = df0[Tcol]
    kx = f"{int(apt_mode)}{int(use_lag)}"
    if apt_mode:
        _say("공동주택(아파트) 전체의 월별 사용량과 계량기 수(세대수)를 씁니다.",
             "공동주택 대시보드와 같은 자료·조건(개별난방용+취사난방용, 가스요금)입니다.",
             ("자료: BigQuery" if apt_live else "BigQuery에 연결하지 못해 저장된 값(~2026-10)을 썼습니다."
              + (" (google-cloud-bigquery 설치 필요)" if "google" in apt_err else "")))
    if use_lag:
        _say("판매량은 검침 기준이라 사용한 시기가 한 달쯤 앞섭니다.", "그래서 이 분석의 기온은 '전월 평균기온'입니다.")

    summary_slot = st.container()          # 계산이 끝난 뒤 결과 수치와 함께 채웁니다

    # ── 분석 시작 연도 ──
    yrs_all = sorted(int(y) for y in df["연"].unique())
    start_opts = [y for y in yrs_all if (df["연"] >= y).sum() >= 36]
    if not start_opts:
        st.info("36개월 이상의 자료가 필요합니다.")
        return
    sc1, sc2 = st.columns([1, 3])
    with sc1:
        start = st.selectbox("이 연도부터 분석", start_opts, index=start_opts.index(2017) if (2017 in start_opts and not apt_mode) else 0,
                             key=f"st_start_{int(apt_mode)}")
    with sc2:
        if apt_mode:
            _say("공동주택 월별 자료는 2021년 1월부터 있습니다.", "자료가 짧아 결과의 폭이 넓을 수 있습니다.")
        else:
            _say("2016년까지는 개별난방 판매량의 집계 기준이 달라 값이 작게 나옵니다.", "2017년부터가 같은 기준이라 기본값을 2017로 두었습니다.")
    m = fit_per_household(df, start)
    if m is None:
        st.info("선택한 기간에 12개월이 모두 있고 36개월 이상이어야 계산할 수 있습니다.")
        return
    d, f, t_ref, clim = m["data"], m["fit"], m["t_ref"], m["clim"]
    H_now = float(d.sort_values("t")["세대수"].iloc[-1])
    slope_all = float(np.polyfit(d["t"].values, d["세대수"].values, 1)[0])     # 실제 세대수 증가(세대/년)

    # ── 1단계: 기온을 같게 맞추는 기준 ──
    st.subheader("① 기온을 같게 맞추기 (추천: 평년 기온)")
    full_years = [int(y) for y, g in d.groupby("연") if g["월"].nunique() == 12]
    opts = ["평년 기온 (분석 기간의 같은 달 평균) — 추천"] + [f"{y}년 기온 그대로" for y in full_years]
    pick = st.selectbox("어떤 기온에 맞춰 비교할까요?", opts, key=f"st_tempbase_{kx}")
    if pick.startswith("평년"):
        an_fix = pd.Series(0.0, index=range(1, 13))
        Tn = clim
    else:
        yy = int(pick[:4])
        Tn = d[d["연"] == yy].set_index("월")["평균기온"].reindex(range(1, 13))
        an_fix = Tn - clim
    _say("평년 기온은 분석 기간의 같은 달 평균입니다.",
         "어떤 해는 춥고 어떤 해는 따뜻해서, 그대로 비교하면 날씨와 세대 변화가 섞입니다.",
         "모든 해를 평범한 한 해의 날씨에 맞추면 세대 변화만 남습니다.",
         f"기준 {'전월 ' if use_lag else ''}월평균기온은 {Tn.min():.1f}℃~{Tn.max():.1f}℃입니다.")

    slope = _grp_slope(f)
    base_m = _month_base(f)
    b, se_b = float(f["coef"][-1]), float(f["se"][-1])
    G0 = float(np.exp(base_m + slope.values * an_fix.values).sum())     # 마지막 시점, 같은 기온일 때 세대당 연 사용량(MJ)
    d["adj"] = np.exp(d["y"].values - (slope.reindex(d["월"]).values * d["an"].values) + (slope.reindex(d["월"]).values * an_fix.reindex(d["월"]).values))
    ann = d[d["연"].isin(full_years)].groupby("연")["adj"].sum()
    sw = float(f["coef"][12])

    # ── 2단계: 세대당 사용량의 변화 ──
    st.subheader("② 세대당 사용량은 해마다 얼마나 줄어들까? (기온이 같을 때)")
    st.markdown("**🌡️ 기온은 이렇게 제외했습니다**\n\n"
                "1. 같은 달끼리만 비교합니다. (1월은 1월끼리)\n\n"
                "2. 그 달이 평년보다 얼마나 추웠는지 계산합니다.\n\n"
                "3. 추워서 늘어난 사용량을 빼고, 평년 기온일 때의 값으로 맞춥니다.\n\n"
                f"참고: 난방기(12~3월)에는 평년보다 1℃ 추우면 세대당 사용량이 약 {-sw:.1%} 늘어납니다.")
    delta_hat = float(np.exp(b) - 1)
    lo_hat, hi_hat = float(np.exp(b - 1.96 * se_b) - 1), float(np.exp(b + 1.96 * se_b) - 1)
    with summary_slot:
        d_r = round(delta_hat * 100, 2) / 100.0          # ③의 기본 입력값과 같은 자리수로 맞춤
        be0 = H_now * (1.0 / (1.0 + d_r) - 1.0) if d_r < 0 else np.nan
        lines = ["**한 줄 요약**",
                 f"- 기준: {'공동주택(아파트)' if apt_mode else '대구 전체 가정용'}, 기온은 {'전월' if use_lag else '같은 달'} 평균기온입니다.",
                 "- 가스 총 사용량은 **세대수 × 세대당 사용량**입니다.",
                 f"- 세대수는 신축 아파트로 늘고 있습니다. (연 **{slope_all:+,.0f}세대**, {slope_all / H_now:+.1%})",
                 f"- 세대당 사용량은 줄고 있습니다. (기온이 같을 때 연 **{delta_hat:+.2%}**)"]
        if delta_hat < 0:
            lines.append(f"- 그래서 세대가 연 약 **{be0:,.0f}세대**({be0 / H_now:.1%}) 이상 늘어야 총 사용량이 늘어납니다.")
            lines.append(f"- 실제 증가({slope_all:,.0f}세대)는 이 기준보다 {'많아서 공급량이 늘어나는 쪽입니다.' if slope_all > be0 else '적어서 공급량이 줄어드는 쪽입니다.'}")
        else:
            lines.append("- 세대당 사용량이 줄지 않아, 세대가 늘면 총 사용량도 늘어납니다.")
        st.markdown("\n\n".join(lines))

    # 신규세대 사용량 옵션: 최근 N년 안에 준공된 단지(새로 들어온 세대)의 평균 사용량
    nh_on = st.toggle("신규세대 사용량", value=False, key="st_nh_on",
                      help="켜면 아래 세대당 사용량이 '최근 5·10년 안에 준공된 단지(새로 들어온 세대)'의 값으로 바뀝니다.")
    nh, u_new, r_new, r_data, nh_years = None, np.nan, 1.0, 1.0, 10
    if nh_on:
        nh_years = st.radio("신규세대 기준", list(NEW_HH_YEARS), index=0, horizontal=True, key="st_nh_years",
                            format_func=lambda v: f"준공 최근 {v}년",
                            help="공동주택 대시보드의 '준공 최근 10년' 기준과 맞춰 기본은 10년입니다.")
        nh = get_new_hh_stats(int(nh_years))
        r_data = nh["mj"] / nh["all_mj"] if nh["all_mj"] else 1.0
        r_new = r_data                      # 자료에서 계산한 값을 그대로 사용 (입력으로 바꾸지 않음)
        u_new = G0 * r_new
        src_line = ("자료: BigQuery (공동주택 대시보드와 동일)" if nh["live"] else
                    "BigQuery에 연결하지 못해 저장된 값(2026-10 기준)을 썼습니다."
                    + (" (google-cloud-bigquery 설치 필요)" if "google" in nh["err"] else ""))
        _say(f"신규세대의 세대당 사용량은 전체 아파트 평균의 **{r_data:.1%}**입니다. (자료로 계산한 값)",
             f"신규세대는 준공 {nh['y0']}~{nh['y1']}년 단지 {nh['apts']:,}개({nh['hh']:,.0f}세대)입니다.",
             f"기간은 최근12개월(~{nh['last']}), 용도는 개별난방용+취사난방용, 요금은 {NEW_HH_CATEGORY}입니다.",
             src_line)

    cols = st.columns(3)
    cols[0].metric("세대당 사용량 연 변화율", f"{delta_hat:+.2%}", f"95% 범위 {lo_hat:+.2%} ~ {hi_hat:+.2%}", delta_color="off")
    if nh_on:
        cols[1].metric(f"신규세대 연 사용량 (준공 최근 {nh_years}년, 기온 고정)", f"{u_new:,.0f} MJ",
                       f"전체 {G0:,.0f} MJ 대비 {r_new - 1:+.1%}", delta_color="off")
    else:
        cols[1].metric("현재 세대당 연 사용량 (기온 고정)", f"{G0:,.0f} MJ")
    cols[2].metric("모델 설명력 R²", f"{f['r2']:.3f}", f"월 {f['n']}개", delta_color="off")
    if len(ann) >= 3:
        k_s = r_new if nh_on else 1.0
        figp = go.Figure()
        if nh_on:
            figp.add_trace(go.Scatter(x=ann.index, y=ann.values, mode="lines", name="전체 평균(참고)",
                                      line=dict(color="#9ca3af", width=2, dash="dot")))
        figp.add_trace(go.Scatter(x=ann.index, y=ann.values * k_s, mode="lines+markers+text",
                                  name=f"신규세대(준공 최근 {nh_years}년)" if nh_on else "세대당 사용량(기온 고정)",
                                  text=[f"{v * k_s:,.0f}" for v in ann.values], textposition="top center",
                                  line=dict(color="#16a34a" if nh_on else "#e8501a", width=3)))
        figp.add_trace(go.Scatter(x=ann.index, y=k_s * G0 * (1 + delta_hat) ** (ann.index.values + 0.5 - t_ref), mode="lines",
                                  name="추세선", line=dict(color="black", width=2, dash="dash")))
        figp.update_layout(height=380, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.2),
                           title=dict(text=("연도별 신규세대 사용량" if nh_on else "연도별 세대당 사용량") + " (같은 기온으로 맞춘 값, MJ/세대·년)",
                                      font=dict(size=14)))
        figp.update_xaxes(dtick=1, tickformat="d")
        figp.update_yaxes(tickformat=",.0f")
        st.plotly_chart(figp, use_container_width=True, config=PLOT_CFG, key="st_pergh")
    _say("같은 날씨라면 한 세대가 쓰는 가스가 해마다 이 비율만큼 변했다는 뜻입니다.",
         "마이너스면 줄어든 것입니다.",
         "가구원 감소, 단열·고효율 보일러, 원룸 증가 같은 이유가 함께 들어 있습니다.",
         "월별 자료라 95% 범위는 실제보다 좁을 수 있어 '대략의 폭'으로만 보세요.")
    if nh_on:
        with st.expander("🏢 신규세대 사용량은 어떻게 구했나요?", expanded=False):
            tb_nh = pd.DataFrame([
                [f"신규세대 (준공 {nh['y0']}~{nh['y1']}년)", nh["apts"], nh["hh"], nh["mj"], r_data],
                ["전체 아파트 평균", nh["all_apts"], nh["all_hh"], nh["all_mj"], 1.0]],
                columns=["구분", "단지 수", "세대수", "세대당 연 사용량(MJ, 실제 날씨)", "전체 대비"])
            st.dataframe(tb_nh.style.format({"단지 수": "{:,.0f}", "세대수": "{:,.0f}", "세대당 연 사용량(MJ, 실제 날씨)": "{:,.0f}", "전체 대비": "{:.1%}"}),
                         use_container_width=True, hide_index=True)
            _say("새 아파트와 전체 아파트를 같은 기간(같은 날씨)에 비교한 비율입니다.",
                 "그래서 날씨 영향이 서로 지워집니다.",
                 "이 비율을 '기온 고정 세대당 사용량'에 곱해 신규세대 사용량으로 씁니다.",
                 "연도별 값은 전체 값에 같은 비율을 곱한 것입니다.",
                 ("전체 값도 같은 공동주택 자료라 기준이 같습니다." if apt_mode else "아파트 자료만 쓰므로 단독·다가구 등은 반영되지 않습니다."),
                 "입주 첫 1~2년은 사용량이 안정되기 전일 수 있습니다.")

    # 시작 연도에 따른 민감도
    sens = []
    for y in [y for y in start_opts if y >= 2017][:6]:
        mm = fit_per_household(df, y)
        if mm is None:
            continue
        bb, ss = float(mm["fit"]["coef"][-1]), float(mm["fit"]["se"][-1])
        dh = float(np.exp(bb) - 1)
        sens.append([f"{y}년~", mm["fit"]["n"], dh, float(np.exp(bb - 1.96 * ss) - 1), float(np.exp(bb + 1.96 * ss) - 1),
                     (1 / (1 + dh) - 1) if dh < 0 else np.nan])
    if sens:
        with st.expander("🔍 분석 시작 연도를 바꾸면 결과가 달라질까? (민감도 확인)", expanded=False):
            st.dataframe(pd.DataFrame(sens, columns=["분석 기간", "월 수", "세대당 사용량 연 변화율", "95% 하한", "95% 상한", "손익분기 세대수 증가율"])
                         .style.format({"세대당 사용량 연 변화율": "{:+.2%}", "95% 하한": "{:+.2%}", "95% 상한": "{:+.2%}", "손익분기 세대수 증가율": "{:.2%}"}, na_rep="-"),
                         use_container_width=True, hide_index=True)
            _say("최근 몇 년만 보면 감소 속도가 더 빠르게 나올 수 있습니다.",
                 "기간에 따라 결과가 달라지므로, 앞으로도 같은 속도로 줄지는 불확실합니다.",
                 "아래에서 변화율을 직접 바꿔 가며 확인하세요.")

    # ── 3단계: 손익분기 ──
    st.subheader("③ 세대가 얼마나 늘어야 총 공급량이 제자리일까? (손익분기)")
    last36 = d[d["t"] > t_ref - 3.0]
    slope_rec = float(np.polyfit(last36["t"].values, last36["세대수"].values, 1)[0]) if len(last36) >= 24 else np.nan
    cc1, cc2 = st.columns(2)
    with cc1:
        dl_pct = st.number_input("세대당 사용량 연 변화율 (%) — 추정값 그대로 쓰거나 직접 바꿔 보세요", -10.0, 5.0,
                                 float(np.clip(round(delta_hat * 100, 2), -10.0, 5.0)), 0.05, format="%.2f", key=f"st_delta_{start}_{kx}")
    delta = dl_pct / 100.0
    with cc2:
        st.markdown(f"**현재 세대수** {H_now:,.0f}세대\n\n"
                    f"**실제 세대수 증가** 평균 {slope_all:+,.0f}세대/년"
                    + (f" (최근 3년 {slope_rec:+,.0f}세대/년)" if not np.isnan(slope_rec) else ""))
    apply_nh = st.toggle("신규세대 사용량 적용", value=False, key="st_nh_apply", disabled=not nh_on,
                         help="켜면 새로 들어오는 세대가 ②의 신규세대 사용량을 쓴다고 계산합니다. 먼저 ②에서 '신규세대 사용량'을 켜세요.")
    if not nh_on:
        _say("② 구역에서 '신규세대 사용량'을 켜면 이 옵션을 쓸 수 있습니다.")
    apply_nh = bool(apply_nh and nh_on)
    h_act = slope_all / H_now if H_now else 0.0                       # 실제 세대수 증가율(연)
    if apply_nh:
        r_eff = r_new
        # 전체 평균의 연 변화율(delta)에는 '신규세대가 평균을 낮춘 효과'가 이미 들어 있으므로, 그만큼을 빼서 기존 세대만의 변화율을 구한다.
        delta_e = (1 + delta) * (1 + h_act) / (1 + r_eff * h_act) - 1
    else:
        r_eff, delta_e = 1.0, delta

    def chg(n):
        """연간 세대수 순증 n일 때 공급량 변화율(기온 같을 때)"""
        return (1 + delta_e) * (1 + r_eff * np.asarray(n, float) / H_now) - 1

    be_n = H_now / r_eff * (1.0 / (1.0 + delta_e) - 1.0)
    be_rate = be_n / H_now
    if apply_nh:
        st.info("**신규세대 사용량 적용 중**\n\n"
                f"- 기존 세대는 해마다 {delta_e:+.2%} 변합니다.\n\n"
                f"- 새로 들어오는 세대는 전체 평균의 {r_eff:.0%}({u_new:,.0f} MJ)를 씁니다.\n\n"
                f"- 전체 평균 {delta:+.2%}에는 신규세대 효과가 섞여 있어, 그만큼을 빼서 중복을 막았습니다.")
    if delta_e >= 0:
        st.success("기존 세대의 사용량이 줄지 않는다고 보면, 세대가 조금만 늘어도 총 공급량이 늘어납니다.")
    else:
        st.success(f"**손익분기: 세대수가 연 {be_rate:.2%}(약 {be_n:,.0f}세대) 늘어야 총 공급량이 제자리입니다.**\n\n"
                   "이보다 많이 늘면 공급량이 늘고, 적게 늘면 줄어듭니다.\n\n"
                   + ("(기온은 같고, 신규세대 사용량 " + f"{r_eff:.0%}" + " 적용)" if apply_nh else "(기온은 같다고 본 경우)"))
    if apply_nh:
        _say(f"계산: (1 + 기존 세대 변화율 {delta_e*100:+.2f}%) × (1 + {r_eff:.2f} × 세대수 증가율) = 1 이 되는 증가율입니다.",
             "쉽게 말해 기존 세대가 줄이는 만큼을 새 세대가 채워야 균형입니다.")
    else:
        _say(f"계산: (1 + 세대수 증가율) × (1 {dl_pct:+.2f}%) = 1 이 되는 증가율입니다.",
             "쉽게 말해 세대당 사용량이 줄어드는 비율만큼은 세대가 늘어야 균형입니다.")

    st.markdown("**신축 아파트 입주와 연결해 보기**")
    n1, n2 = st.columns(2)
    with n1:
        new_in = st.number_input("연간 신규 입주 세대 (가정)", 0, 200000, 20000, 1000, key="st_newin",
                                 help="대구 신축 아파트 입주 물량(연 2만 세대 내외).")
    default_ratio = int(np.clip(round(slope_all / new_in * 100), 10, 100)) if new_in > 0 and slope_all > 0 else 60
    with n2:
        ratio = st.slider("신규 입주 중 실제 세대수 순증 비율 (%)", 10, 100, default_ratio, 5, key=f"st_ratio_{new_in}_{start}_{kx}",
                          help="입주가 2만 세대여도 이사·멸실·합가 등으로 전체 세대수는 그만큼 늘지 않습니다. "
                               "기본값은 '실제 세대수 증가 ÷ 입주 가정'입니다.")
    n_in = new_in * ratio / 100.0
    need_in = be_n / (ratio / 100.0)
    g_in = float(chg(n_in))
    k1, k2, k3 = st.columns(3)
    k1.metric("손익분기에 필요한 세대수 증가", f"{max(be_n, 0):,.0f} 세대/년")
    k2.metric(f"필요한 신규 입주 (순증비율 {ratio}%)", f"{max(need_in, 0):,.0f} 세대/년")
    k3.metric(f"입주 {new_in:,.0f}세대일 때 공급량", f"{g_in:+.2%} /년", "증가" if g_in > 0 else "감소", delta_color="off")

    # ── 4단계: 그림 ──
    S0 = H_now * G0 / 1000.0                                          # GJ/년 (같은 기온, 현재 규모)
    xs = np.arange(0, 40001, 500)
    figa = go.Figure()
    if apply_nh:
        figa.add_trace(go.Scatter(x=xs, y=((1 + delta) * (1 + xs / H_now) - 1) * 100, mode="lines", name="신규세대 사용량 미적용",
                                  line=dict(color="#9ca3af", width=2, dash="dot"),
                                  hovertemplate="미적용: 세대 +%{x:,.0f} → %{y:+.2f}%<extra></extra>"))
    figa.add_trace(go.Scatter(x=xs, y=chg(xs) * 100, mode="lines", name="신규세대 사용량 적용" if apply_nh else "공급량 변화율",
                              line=dict(color="#2563eb", width=4),
                              hovertemplate="세대 +%{x:,.0f} → %{y:+.2f}%<extra></extra>"))
    figa.add_hline(y=0, line_color="gray", line_width=1)
    marks = []
    if 0 <= be_n <= 40000:
        marks.append((be_n, f"손익분기 {be_n:,.0f}", "#16a34a", "top right"))
    if abs(n_in - slope_all) < 400:
        marks.append((slope_all, f"실제 증가 ≈ 입주 순증 {slope_all:,.0f}", "#e8501a", "top left"))
    else:
        marks.append((slope_all, f"실제 증가 {slope_all:,.0f}", "#e8501a", "top left"))
        marks.append((n_in, f"입주 순증 {n_in:,.0f}", "#7c3aed", "bottom right"))
    for xv, nm, colr, pos in marks:
        if 0 <= xv <= 40000:
            figa.add_vline(x=xv, line_dash="dash", line_color=colr, annotation_text=nm, annotation_position=pos)
    figa.update_layout(height=420, margin=dict(t=60, b=10), showlegend=apply_nh, legend=dict(orientation="h", y=-0.25),
                       title=dict(text="연간 세대수 순증 → 공급량 변화율 (기온 같을 때" + (", 신규세대 사용량 적용)" if apply_nh else ")"), font=dict(size=14)),
                       xaxis_title="연간 세대수 순증 (세대)", yaxis_title="공급량 변화율 (%/년)")
    figa.update_xaxes(tickformat=",")
    figa.update_yaxes(ticksuffix="%")
    st.plotly_chart(figa, use_container_width=True, config=PLOT_CFG, key="st_figa")

    yrs_f = np.arange(0, 11)

    def path_idx(n):
        v, out = 1.0, [1.0]
        for _ in yrs_f[1:]:
            v = (v + r_eff * n / H_now) * (1 + delta_e)        # 매년 신규 유입 후, 전체가 같은 비율로 변함
            out.append(v)
        return np.array(out) * 100

    sc = [("세대 증가 없음", 0.0, "#6b7280"), (f"실제 평균 ({slope_all:+,.0f}/년)", slope_all, "#e8501a"),
          (f"입주 {new_in:,.0f}세대 (순증 {n_in:,.0f})", n_in, "#7c3aed")]
    if be_n > 0:
        sc.append((f"손익분기 ({be_n:,.0f}/년)", be_n, "#16a34a"))
    figb = go.Figure()
    xyr = np.round(t_ref + yrs_f)
    for nm, n, colr in sc:
        figb.add_trace(go.Scatter(x=xyr, y=path_idx(n), mode="lines+markers", name=nm, line=dict(color=colr, width=3)))
    figb.add_hline(y=100, line_color="gray", line_width=1)
    figb.update_layout(height=400, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.2),
                       title=dict(text="앞으로 10년: 공급량 지수 (현재=100, 기온 같음" + (", 신규세대 사용량 적용)" if apply_nh else ")"), font=dict(size=14)))
    figb.update_xaxes(dtick=1, tickformat="d")
    st.plotly_chart(figb, use_container_width=True, config=PLOT_CFG, key="st_figb")

    rows = []
    for nm, n in [("0 세대", 0.0)] + [(f"{v:,} 세대", float(v)) for v in (5000, 10000, 15000, 20000, 25000, 30000)] + \
                 [("실제 평균", slope_all)] + ([("손익분기", be_n)] if be_n > 0 else []):
        g = float(chg(n))
        rows.append([nm, n, n / H_now, g, S0 * g])
    tb = pd.DataFrame(rows, columns=["구분(연간 세대 순증)", "세대수 순증", "세대수 증가율", "공급량 변화율", "공급량 변화(GJ/년)"])
    st.dataframe(tb.style.format({"세대수 순증": "{:,.0f}", "세대수 증가율": "{:+.2%}", "공급량 변화율": "{:+.2%}",
                                  "공급량 변화(GJ/년)": "{:+,.0f}"}), use_container_width=True, hide_index=True)
    _say(f"기준 공급량(같은 기온, 현재 세대수)은 연 {S0:,.0f} GJ입니다.", "변화 GJ는 이 값에 변화율을 곱한 것입니다.")

    st.info("**이렇게 읽으세요**\n\n"
            "- 1단계: 날씨를 평범한 해로 통일해 날씨 때문에 늘고 준 것을 제거합니다.\n\n"
            "- 2단계: 그래도 세대당 사용량이 해마다 줄어드는 비율을 계산합니다.\n\n"
            "- 3단계: 그만큼을 메우려면 세대가 연 몇 세대 늘어야 하는지가 손익분기입니다.\n\n"
            "- '신규세대 사용량 적용'을 켜면 새 세대가 평균보다 적게 쓴다는 점이 반영되어 손익분기가 달라집니다.\n\n"
            "- 시나리오가 손익분기보다 크면 공급량이 늘고, 작으면 줄어듭니다.\n\n"
            "**주의**\n\n"
            "- 세대당 사용량이 줄어드는 속도가 앞으로도 같다고 가정한 계산입니다.\n\n"
            "- 분석 시작 연도에 따라 감소 속도가 달라집니다.\n\n"
            "- 숫자는 방향과 대략의 크기를 보는 용도로 쓰세요.")


def render_corr_analysis():
    st.title("📐 상관도 분석 (가정용 공급량 vs 기온·인구·세대수)")
    st.markdown("""
    <div class="info-box" style="background:#f4f8fc;border-radius:8px;padding:0.9rem 1.4rem;border-left:4px solid #2c5f8a;font-size:0.92rem;line-height:1.8;">
    <b>확인하려는 가설</b><br>
    ① 기온 영향을 걷어내도 가정용 공급량은 늘고 있다 &nbsp;② 인구는 줄지만 <b>세대수는 늘어</b> 세대당 기저 사용량 때문에 공급량이 는다 &nbsp;③ 신축 아파트 입주(연 2만 세대 내외)가 세대수·공급량 증가에 영향을 준다<br>
    원값 상관 · 전년동월(YoY) 상관 · 기온제거 상관 · 회귀(기온 통제)로 나눠 봅니다.
    </div>""", unsafe_allow_html=True)

    factor_df, err = load_factor_sheet_2045(FACTOR_SHEET_URL)
    if err or factor_df is None:
        st.warning(f"{err} — 구글시트가 '링크가 있는 모든 사용자 보기'로 공유되어 있는지 확인하세요.")
        return

    with st.expander("🗂️ 데이터 점검 (요인 시트에 채워야 할 열)", expanded=False):
        st.markdown(f"[요인 시트 열기]({FACTOR_SHEET_LINK}) · 헤더에 아래 키워드가 들어 있으면 자동 인식됩니다.")
        rows = []
        for std, keys in FACTOR_COLS:
            label = {"시트공급량": "공급량(전 용도, MJ)", "개별난방GJ": "개별난방 판매량(GJ)", "개별난방m3": "개별난방 판매량(m3)",
                     "청구전_대구만": "청구전(대구만)"}.get(std, std)
            if std in factor_df.columns and factor_df[std].notna().any():
                s = factor_df[std]
                per = factor_df.loc[s.notna(), "날짜"]
                rows.append([label, "/".join(keys), "✅ 있음", int(s.notna().sum()), f"{per.min():%Y-%m} ~ {per.max():%Y-%m}"])
            elif std in factor_df.columns:
                rows.append([label, "/".join(keys), "⚠️ 열만 있고 비어 있음", 0, "-"])
            else:
                rows.append([label, "/".join(keys), "❌ 열 없음", 0, "-"])
        st.dataframe(pd.DataFrame(rows, columns=["항목", "헤더 키워드", "상태", "채워진 개월", "기간"]),
                     use_container_width=True, hide_index=True)

    # 가정용 월 공급량 (기존 함수 재사용: 구글 시트 → 저장소 엑셀 순)
    hh_df = None
    try:
        hh_df, _src = get_household_monthly(_read_repo_bytes(HH_SUPPLY_FILE))
    except Exception:
        hh_df = None
    targets = (([TARGET_IND] if "개별난방GJ" in factor_df.columns and factor_df["개별난방GJ"].notna().sum() >= 24 else [])
               + ([TARGET_HH] if hh_df is not None else [])
               + ([TARGET_SHEET] if "시트공급량" in factor_df.columns else []))
    if not targets:
        st.warning("분석할 공급량 데이터가 없습니다 (가정용 월 공급량 시트 또는 요인 시트의 공급량 열 필요).")
        return

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        target = st.selectbox("분석 대상 공급량", targets, key="corr_target")
    base = build_corr_base(factor_df, hh_df, target)
    if base is None or base.empty:
        st.warning("공급량과 요인 시트가 겹치는 기간이 없습니다.")
        return
    base = add_lag(base.sort_values(["연", "월"]).reset_index(drop=True))
    yrs = sorted(int(y) for y in base["연"].unique())
    with c2:
        if len(yrs) >= 2:
            y_lo, y_hi = st.select_slider("분석 연도 범위", options=yrs, value=(yrs[0], yrs[-1]), key="corr_years")
        else:
            y_lo, y_hi = yrs[0], yrs[-1]
    with c3:
        method = st.radio("상관 방법", ["Pearson", "Spearman"], key="corr_method")
    df = base[(base["연"] >= y_lo) & (base["연"] <= y_hi)].reset_index(drop=True)
    df = add_derived(df)
    fit = fit_temp_poly(df) if "평균기온" in df.columns else None
    if "전월평균기온" in df.columns:                     # 전월 기온이 더 잘 맞으면 그것으로 기온 영향을 계산
        fit_l = fit_temp_poly(df, T="전월평균기온")
        if fit_l is not None and (fit is None or fit_l["r2"] > fit["r2"]):
            fit = fit_l
    if fit is not None:
        df = temp_adjust(df, fit)
    st.caption(f"분석 기간 {int(df['연'].min())}-{int(df.loc[df['연'].idxmin(), '월']):02d} ~ "
               f"{int(df['연'].max())}-{int(df.loc[df['연'].idxmax(), '월']):02d} · 월 {len(df)}건 · 공급량 단위 GJ")

    t1, t2, t3, t4 = st.tabs(["📊 상관 매트릭스", "🌡️ 기온 영향 분리", "🏠 세대수·세대원수 가설", "🏗️ 신축 아파트 입주"])
    with t1:
        _tab_matrix(df, method)
    with t2:
        _tab_temp(df, fit)
    with t3:
        _tab_household(df, fit)
    with t4:
        _tab_new_supply(df)

    render_same_temp_section(df, target)



def main():
    st.title("🔥 도시가스 공급량 중장기 추정 (~2045)")
    st.caption("2035년까지 작성된 계획을 2045년까지 연장합니다. 가정용은 기온·공동주택 시나리오로, 나머지 용도는 추세 모델(데이터에서 계수 추정)로 계산합니다. (단위: GJ)")

    # ── 데이터 파일 (저장소 파일 우선, 필요 시 교체) ──
    repo_path = _repo_plan_path()
    up = None  # 계획 엑셀은 저장소 파일을 사용 (사이드바 업로드 제거)
    if up is not None:
        data, src_name = up.getvalue(), up.name
    elif repo_path:
        with open(repo_path, "rb") as f:
            data = f.read()
        src_name = os.path.basename(repo_path)
    else:
        st.info(f"👈 저장소에 '{REPO_PLAN_FILE}'이 없습니다. 왼쪽에서 엑셀을 업로드하세요.")
        return

    try:
        cands = load_layouts(data)
    except Exception as e:
        st.error(f"엑셀을 열 수 없습니다: {e}")
        return
    if not cands:
        st.error("연도 헤더(예: 2025년)와 '합계' 행이 있는 표를 찾지 못했습니다.")
        return
    sheet = list(cands)[0]
    if len(cands) > 1:
        sheet = st.sidebar.selectbox("시트", list(cands))
    layout = cands[sheet]
    base_end = layout["base_end"]
    if base_end >= TARGET_END:
        # 엑셀에 이미 2045년까지 값이 들어 있어도(이전 추정 결과), 원래 계획 마지막 해(2035)까지만 계획으로 보고 이후는 다시 추정해 덮어씁니다.
        base_end = PLAN_END
        layout = dict(layout, base_end=PLAN_END)
    hist = layout["hist"]
    hy = [y for y in hist.columns if y <= base_end]
    labels = layout["labels"]
    # 저장소 엑셀(업로드 아님)의 2026~2029년 값이 확정값과 다르면 확정값으로 교체 (엑셀 다운로드에도 반영)
    conf_over = {}
    if up is None:
        hist = hist.copy()
        for r in layout["data_rows"]:
            for y, v in CONFIRMED_VALUES.get(labels[r], {}).items():
                if y in hist.columns and (np.isnan(hist.loc[r, y]) or abs(hist.loc[r, y] - v) > 0.5):
                    hist.loc[r, y] = v
                    conf_over.setdefault(r, {})[y] = v
        layout = dict(layout, hist=hist)
        if conf_over:
            st.info("저장소 엑셀의 2026∼2029년 값이 확정값과 달라, 확정값(2026∼2029년)으로 교체해서 계산·다운로드합니다. "
                    "저장소 엑셀을 확정값 파일로 교체하면 이 안내는 사라집니다.")
    st.caption(f"📄 {src_name} · {base_end}년까지의 계획을 {TARGET_END}년까지 연장")

    # ── 추정 범위 (옵션1/2) ──
    scope2 = True  # 2030~2045년 추정이 기본 (옵션 선택 삭제)
    anchor_year = base_end
    if scope2:
        cands_y = [y for y in hy if 2025 <= y < base_end]
        anchor_year = st.number_input("확정 마지막 연도 (이 해까지는 확정, 다음 해부터 추정)", min_value=min(cands_y), max_value=max(cands_y),
                                      value=2029 if 2029 in cands_y else max(cands_y), step=1, key="p45_conf")
        anchor_year = int(anchor_year)
        st.caption(f"✔ {anchor_year}년까지 확정. 가정용(취사/개별·중집)은 {anchor_year + 1}∼{base_end}년 기존 계획 대신 기온 시뮬레이션 값을 사용하고, "
                   f"그 외 용도는 {anchor_year + 1}∼{base_end}년 기존 계획을 유지한 채 {base_end + 1}년부터 추세 모델로 추정합니다.")

    # ── 사이드바: 추세 옵션 ──
    with st.sidebar:
        st.markdown("---")
        st.header("📈 추세 옵션")
        mlabel = st.radio("추세 모델", list(MODELS), index=0, key="p45_model")
        gm = MODELS[mlabel]
        start_opts = [y for y in hy if y <= base_end - 3]
        default_start = 2029 if 2029 in start_opts else start_opts[0]
        train_start = st.select_slider(
            "학습 시작 연도", options=start_opts, value=default_start, key="p45_start",
            help="이 연도부터 {}년까지의 값으로 모델을 학습합니다. 기본 2029년 = 추세로 작성된 구간(2026∼2028 확정계획의 설비 증설 등 단절 구간 제외)".format(base_end))
        anchor = st.checkbox(f"{base_end}년 값에서 이어붙이기", value=True, key="p45_anchor",
                             help="모델선과 마지막 해 값의 차이만큼 평행이동해서 2036년에 값이 갑자기 튀지 않게 합니다.")
        st.caption(f"학습 구간: {train_start}∼{base_end}년 ({base_end - train_start + 1}개 점)")
        st.markdown("---")
        st.header("🖼️ 표시 옵션")
        y0 = st.checkbox("Y축을 0부터 표시", value=True, key="p45_y0",
                         help="체크하면 변동 비율이 실제 크기 그대로 보입니다. 해제하면 축을 확대해 작은 변화도 크게 보입니다.")
        st.markdown("---")
        st.header("🚚 수송용")
        hold_tr = st.checkbox("2035년 수준으로 임시 유지", value=True, key="p45_trhold",
                              help="수송용은 담당부서 자료를 받기로 해서, 자료 수령 전까지 2035년 값을 그대로 둡니다. 예측값이 아니라 자리표시입니다. 해제하면 선택한 추세 모델로 계산합니다.")

    render_history_section(y0)
    hh = render_household_section(layout, hist, hy, labels, base_end, y0, anchor_year, scope2)
    render_final_summary()
    # 옵션2: 가정용 기존 계획(anchor+1~base_end)을 시뮬레이션 값으로 대체
    over = {}
    if scope2 and hh["apply"]:
        hist = hist.copy()
        for r, ser in hh["rows"].items():
            over[r] = ser[[y for y in ser.index if y <= base_end]]
            for y, v in over[r].items():
                hist.loc[r, y] = v
        layout = dict(layout, hist=hist)

    st.markdown("---")
    other = st.toggle("🔎 타용도 분석 (가정용 외 용도의 추세 모델·결과 그래프 보기)", value=False, key="p45_other",
                      help="켜면 가정용 외 용도의 추세 모델 선택, 기울기 조정, 합계·용도별 그래프와 상세표가 나타납니다. 꺼도 엑셀 다운로드에는 현재 설정이 그대로 반영됩니다.")
    adv, mult_pct, phi = False, 100, 1.0
    row_model, row_mult, row_rate = {}, {}, {}
    if other:
        st.markdown(f"#### 나머지 용도 추세 모델: {mlabel}")
        st.info(MODEL_DESC[gm])

        # ── [추가 옵션] 기울기 직접 조정 ──
        adv = st.toggle("⚙️ 추가 옵션 (기울기 직접 조정)", value=False, key="p45_adv",
                        help="모델이 추정한 증감 추세의 기울기를 시나리오 가정으로 직접 조정합니다. 꺼두면 모델 추정값 그대로입니다.")
        mult_pct, phi = 100, 1.0
        if adv:
            a1, a2 = st.columns(2)
            with a1:
                mult_pct = st.slider("기울기 배율 (%)", 0, 200, 100, 5, key="p45_mult",
                                     help="100% = 모델 추정 그대로, 50% = 연간 증감폭을 절반으로, 0% = 증감 없음(보합), 150% = 1.5배 가파르게")
            with a2:
                phi = st.slider("감쇠계수", 0.50, 1.00, 1.00, 0.01, key="p45_phi",
                                help="1.00 = 적용 안 함. 0.90이면 매년 증감폭이 전년의 90%로 줄어듭니다(매년 10%씩 감소).")
            st.caption("⚠️ 이 값은 모델이 데이터에서 추정한 것이 아니라 **사용자가 정하는 시나리오 가정**입니다. "
                       "엑셀의 '2045확장_적용내역' 시트에 함께 기록됩니다.")

        # ── 용도별 모델/기울기 개별 지정 ──
        seed = []
        for r in layout["data_rows"]:
            if np.isnan(hist.loc[r, hy].values.astype(float)).all():
                continue
            row = {"행": r, "용도": labels[r], "모델": FOLLOW_GLOBAL}
            if adv:
                row["기울기 배율(%)"] = np.nan
                row["직접 증감률(%/년)"] = np.nan
            seed.append(row)
        col_cfg = {"모델": st.column_config.SelectboxColumn("모델", options=[FOLLOW_GLOBAL] + list(MODELS)),
                   "행": st.column_config.NumberColumn("엑셀 행", width="small")}
        if adv:
            col_cfg["기울기 배율(%)"] = st.column_config.NumberColumn(
                "기울기 배율(%)", min_value=0, max_value=300, step=5, format="%.0f",
                help="비워두면 위의 전체 배율을 따릅니다")
            col_cfg["직접 증감률(%/년)"] = st.column_config.NumberColumn(
                "직접 증감률(%/년)", step=0.1, format="%.2f",
                help="입력하면 모델 대신 '마지막 값 × (1+증감률)^t'로 계산합니다 (예: -0.5)")
        with st.expander("🔧 용도별로 다른 모델 / 기울기 적용 (선택)", expanded=False):
            st.caption("용도마다 흐름이 다르므로 필요하면 모델을 따로 지정하세요. 아래 '모델 비교'에서 용도별 결과를 먼저 볼 수 있습니다."
                       + (" 기울기 배율·직접 증감률은 비워두면 적용되지 않습니다." if adv else " 기울기는 위의 '추가 옵션'을 켜면 용도별로도 조정할 수 있습니다."))
            edited = st.data_editor(
                pd.DataFrame(seed), hide_index=True, use_container_width=True, disabled=["행", "용도"],
                column_config=col_cfg, key=f"p45_ed_{sheet}_{int(adv)}")
        row_model, row_mult, row_rate = {}, {}, {}
        for _, rw in edited.iterrows():
            r = int(rw["행"])
            row_model[r] = None if rw["모델"] == FOLLOW_GLOBAL else MODELS[rw["모델"]]
            if adv:
                if pd.notna(rw.get("기울기 배율(%)")):
                    row_mult[r] = float(rw["기울기 배율(%)"])
                if pd.notna(rw.get("직접 증감률(%/년)")):
                    row_rate[r] = float(rw["직접 증감률(%/년)"])


    tr_rows = [r for r in layout["data_rows"] if "수송" in labels[r]]

    def finalize(p, u):
        """가정용(확정 시)은 시뮬레이션 값, 수송용은 임시 유지 값으로 교체"""
        p, u = p.copy(), dict(u)
        if hold_tr:
            for r in tr_rows:
                if r in p.index:
                    p.loc[r] = float(hist.loc[r, base_end])
                    u[r] = "hold"
        if hh["apply"]:
            for r, ser in hh["rows"].items():
                if r in p.index:
                    p.loc[r] = ser.reindex(p.columns).values
                    u[r] = "hh"
        return p, u

    proj, used, notes = build_projection(layout, gm, train_start, anchor, row_model,
                                         mult_pct / 100.0, phi, row_mult, row_rate)
    proj, used = finalize(proj, used)
    adjusted = bool(adv and (mult_pct != 100 or phi != 1.0 or row_mult or row_rate))
    proj0 = finalize(*build_projection(layout, gm, train_start, anchor, row_model)[:2])[0] if adjusted else None
    if proj.empty:
        st.error("예측할 수 있는 용도 행이 없습니다.")
        return
    rows = [r for r in layout["data_rows"] if r in proj.index]
    full = pd.concat([hist.loc[rows, hy], proj.loc[rows]], axis=1)
    full.index = [labels[r] for r in rows]
    tot = full.sum()
    if other:
        warn = {r: n for r, n in notes.items() if not n.startswith("직접")}
        if warn:
            st.warning("⚠️ " + " / ".join(f"{labels[r]}: {n}" for r, n in warn.items()))

        # ── 결과 요약 ──
        st.markdown("### 결과")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{base_end}년 합계", f"{tot[base_end]:,.0f}")
        k2.metric("2040년 합계", f"{tot[2040]:,.0f}", f"{tot[2040] / tot[base_end] - 1:+.1%}")
        k3.metric(f"{TARGET_END}년 합계", f"{tot[TARGET_END]:,.0f}", f"{tot[TARGET_END] / tot[base_end] - 1:+.1%}")
        k4.metric(f"연평균 증감률 ({base_end}→{TARGET_END})",
                  f"{(tot[TARGET_END] / tot[base_end]) ** (1 / (TARGET_END - base_end)) - 1:+.2%}")

        t1, t2, t3, t4 = st.tabs(["📈 합계 추이", "🧪 모델 비교 (용도별)", "🧱 용도별 추이", "📋 연도별 상세표"])

        with t1:
            M = 1e6
            hist_tot = tot[[y for y in tot.index if 2026 <= y <= base_end]]
            sel = tot[[y for y in tot.index if y >= base_end]]
            label_years = {hist_tot.index[0], base_end, 2040, TARGET_END}
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hist_tot.index, y=hist_tot.values / M, mode="lines+markers+text", name="계획/실적",
                line=dict(color="gray", width=3), textposition="top center",
                text=[f"{v / M:.1f}" if y in label_years else "" for y, v in hist_tot.items()],
                hovertemplate="%{x}년: %{y:,.2f} 백만GJ<extra></extra>"))
            ymax = max(hist_tot.max(), tot.max())
            if adjusted:
                t0 = proj0.loc[rows].sum(axis=0)
                ymax = max(ymax, t0.max())
                fig.add_trace(go.Scatter(
                    x=[base_end] + list(t0.index), y=[hist_tot[base_end] / M] + list(t0.values / M), mode="lines",
                    name=f"{mlabel} (조정 전)", line=dict(color="gray", width=2, dash="dot"),
                    hovertemplate="%{x}년: %{y:,.2f} 백만GJ<extra></extra>"))
            fig.add_trace(go.Scatter(
                x=sel.index, y=sel.values / M, mode="lines+markers+text",
                name=f"{mlabel}" + (" (기울기 조정)" if adjusted else ""),
                line=dict(color="royalblue", width=4), textposition="top center",
                text=[f"{v / M:.1f}" if y in label_years else "" for y, v in sel.items()],
                hovertemplate="%{x}년: %{y:,.2f} 백만GJ<extra></extra>"))
            fig.add_vrect(x0=base_end + 0.5, x1=TARGET_END + 0.5, fillcolor="royalblue", opacity=0.07,
                          annotation_text="추세 예측", annotation_position="inside top")
            fig.update_xaxes(dtick=2, tickformat="d")
            fig.update_yaxes(title="백만 GJ", tickformat=",.0f" if y0 else ",.1f")
            if y0:
                fig.update_yaxes(range=[0, ymax / M * 1.15])
            fig.update_layout(height=440, margin=dict(t=20), legend=dict(orientation="h", y=-0.2))
            show_chart(fig)
            st.caption("Y축을 0부터 표시합니다. 사이드바 '표시 옵션'에서 확대 보기로 바꿀 수 있습니다." if y0
                       else "⚠️ Y축을 확대해서 표시 중입니다. 작은 변화도 크게 보일 수 있습니다.")

        with t2:
            st.caption("용도를 고르면 6개 모델의 예측을 한 화면에서 비교합니다. 검증오차는 학습 구간의 마지막 3개 연도를 가리고 예측했을 때의 평균 오차율로, "
                       "값이 작을수록 최근 흐름을 잘 맞춘 모델입니다. (점이 적어 참고용이며, 계획값 자체가 추세로 작성된 구간이라 '계획과의 일치도'로 이해하세요.) 이 탭은 추가 옵션 적용 전 모델 원본 값입니다.")
            pick = st.selectbox("용도", ["합계"] + [labels[r] for r in rows], key="p45_pick")
            if pick == "합계":
                series = hist.loc[rows, hy].sum(axis=0).values.astype(float)
            else:
                rr = [r for r in rows if labels[r] == pick][0]
                series = hist.loc[rr, hy].values.astype(float)
            figm = go.Figure()
            figm.add_trace(go.Scatter(x=hy, y=series, mode="lines+markers", name="계획/실적",
                                      line=dict(color="gray", width=3)))
            recs, ymax_c = [], float(np.nanmax(series))
            for lab, key in MODELS.items():
                if pick == "합계":
                    pm, _, _ = build_projection(layout, key, train_start, anchor, {})
                    pm, _ = finalize(pm, {})
                    p = pm.loc[rows].sum(axis=0).values
                else:
                    p, _ = project(hy, series, TARGET_END - base_end, key, train_start, anchor)
                ymax_c = max(ymax_c, float(np.nanmax(p)))
                fy = list(range(base_end + 1, TARGET_END + 1))
                figm.add_trace(go.Scatter(x=[base_end] + fy, y=[series[-1]] + list(p), mode="lines",
                                          name=lab, line=dict(width=4 if key == gm else 1.8)))
                mape = backtest_mape(hy, series, key, train_start, anchor)
                recs.append({"모델": lab, "2040년": p[4], f"{TARGET_END}년": p[-1],
                             f"{TARGET_END}년 vs {base_end}년": p[-1] / series[-1] - 1 if series[-1] else np.nan,
                             "검증오차(MAPE)": mape})
            if pick != "합계" and rr in hh["rows"] and hh["apply"]:
                hv = hh["rows"][rr].reindex(range(base_end + 1, TARGET_END + 1)).values
                ymax_c = max(ymax_c, float(np.nanmax(hv)))
                figm.add_trace(go.Scatter(x=[base_end] + list(range(base_end + 1, TARGET_END + 1)), y=[series[-1]] + list(hv),
                                          mode="lines+markers", name="★ 가정용 기온 시뮬레이션 (확정)",
                                          line=dict(color="black", width=4)))
            figm.add_vrect(x0=base_end + 0.5, x1=TARGET_END + 0.5, fillcolor="royalblue", opacity=0.07)
            figm.update_xaxes(dtick=2, tickformat="d")
            figm.update_layout(height=440, legend=dict(orientation="h", y=-0.25), margin=dict(t=20), yaxis_title="GJ")
            if y0:
                figm.update_yaxes(range=[0, ymax_c * 1.1])
            show_chart(figm)
            if pick == "합계":
                st.caption("합계는 가정용 확정값과 수송용 임시 유지를 반영한 값이며, 각 모델은 나머지 용도에 적용됩니다.")
            elif pick != "합계" and rr in tr_rows and hold_tr:
                st.caption("수송용은 담당부서 자료 수령 전까지 2035년 수준을 임시로 유지 중이라 최종 결과에는 아래 모델선이 쓰이지 않습니다.")
            st.dataframe(pd.DataFrame(recs).set_index("모델").style.format(
                {"2040년": "{:,.0f}", f"{TARGET_END}년": "{:,.0f}", f"{TARGET_END}년 vs {base_end}년": "{:+.1%}",
                 "검증오차(MAPE)": "{:.1%}"}, na_rep="-"), use_container_width=True)

        with t3:
            long = full.reset_index().melt(id_vars="index", var_name="연", value_name="값").rename(columns={"index": "용도"})
            long = long[long["연"] >= 2026]
            long["구분"] = np.where(long["연"] <= base_end, "계획/실적", "추세예측")
            bridge = long[long["연"] == base_end].copy()
            bridge["구분"] = "추세예측"
            long_l = pd.concat([long, bridge], ignore_index=True)
            order = {"용도": list(full.index)}
            as_idx = st.checkbox(f"{base_end}년 = 100 지수로 보기 (용도별 규모 차이가 클 때 추천)", value=True, key="p45_idx")
            if as_idx:
                basev = long[long["연"] == base_end].set_index("용도")["값"]
                long_l["표시값"] = long_l.apply(lambda x: x["값"] / basev[x["용도"]] * 100 if basev[x["용도"]] else np.nan, axis=1)
                ylab = f"{base_end}년=100"
            else:
                long_l["표시값"], ylab = long_l["값"], "GJ"
            figl = px.line(long_l, x="연", y="표시값", color="용도", line_dash="구분", markers=True,
                           category_orders=order, labels={"표시값": ylab})
            figl.add_vrect(x0=base_end + 0.5, x1=TARGET_END + 0.5, fillcolor="royalblue", opacity=0.07)
            figl.update_xaxes(dtick=2, tickformat="d")
            figl.update_layout(height=480)
            show_chart(figl)
            figb = px.bar(long, x="연", y="값", color="용도", category_orders=order, title="연도별 용도 구성 (누적)")
            figb.add_vline(x=base_end + 0.5, line_dash="dash", line_color="royalblue")
            figb.update_xaxes(dtick=2, tickformat="d")
            figb.update_layout(height=460)
            show_chart(figb)

        with t4:
            table = full.copy()
            table.loc["합계"] = tot
            table.loc["전년 대비 증감"] = tot.pct_change()
            table.columns = [f"{y}년" + ("" if y <= base_end else " ▶") for y in table.columns]
            num_rows = [i for i in table.index if i != "전년 대비 증감"]
            sty = table.style.format("{:,.0f}", subset=pd.IndexSlice[num_rows, :], na_rep="")
            sty = sty.format("{:+.2%}", subset=pd.IndexSlice[["전년 대비 증감"], :], na_rep="")
            st.dataframe(sty, use_container_width=True)
            st.caption(f"▶ 표시는 {base_end}년 이후 예측 값입니다. 가정용은 기온 시뮬레이션(확정 시), 수송용은 임시 유지, 나머지는 선택한 추세 모델입니다.")


    # ── 엑셀 다운로드 ──
    st.markdown("### 엑셀 다운로드")
    notes_x = list(hh["notes"]) if hh["rows"] else []
    if hold_tr and tr_rows:
        notes_x.append(["수송용", f"{base_end}년 수준 임시 유지 (담당부서 자료 수령 후 교체 필요)"])
    extra = {"on": adjusted, "mult_pct": mult_pct, "phi": phi, "row_mult": row_mult, "row_rate": row_rate, "notes": notes_x, "overrides": _merge_over(over, conf_over),
             "conf_year": anchor_year if scope2 else 2029}
    out = write_workbook(data, sheet, layout, proj, used, gm, train_start, anchor, extra)
    st.download_button(
        "📥 2045 확장 엑셀 다운로드", data=out,
        file_name=f"중장기공급량추정_{TARGET_END}_{mlabel.split('. ')[1].split('(')[0].strip().replace(' ', '')}{'_기울기조정' if adjusted else ''}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
    st.caption("원본 서식·수식은 유지되고, 합계/전년대비/증감/비율 행은 수식으로 2045년까지 확장됩니다. 적용한 모델은 엑셀 끝의 '2045확장_적용내역' 시트에 기록됩니다.")


PAGE_FORECAST = "1. 중장기 공급량 추정"
PAGE_CORR = "2. 상관도 분석"


if __name__ == "__main__":
    with st.sidebar:
        _page = st.radio("📂 메뉴", [PAGE_FORECAST, PAGE_CORR], key="app_page")
        st.markdown("---")
    if _page == PAGE_CORR:
        render_corr_analysis()
    else:
        main()
