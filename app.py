# app.py — 도시가스 공급량·판매량 예측
# Tab 1: 학습 기간 추천 (기온 학습 기간 + Poly-3 학습 기간)
# Tab 2: 공급량 예측 (Poly-3 + Normal/Best/Conservative)
# Tab 3: 판매량 예측 (냉방용) — 동절기/하절기 분리 모델(Ver1/Ver2/Ver3) + 계획 비교
# ──────────────────────────────────────────────
import re
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import requests
from io import StringIO, BytesIO
import plotly.graph_objects as go
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

st.set_page_config(page_title="도시가스 공급량·판매량 예측", page_icon="📊", layout="wide")

# ══════════════════════════════════════════════
# 접속 비밀번호 (첫 화면 로그인)
# ══════════════════════════════════════════════
APP_PASSWORD = "cbm1234"

if not st.session_state.get("authenticated", False):
    st.title("🔒 도시가스 공급량·판매량 예측")
    st.caption("대성에너지(주) 마케팅본부 · 접속하려면 비밀번호를 입력하세요.")
    with st.form("login_form"):
        _pw_input = st.text_input("비밀번호", type="password", key="login_pw")
        _login_clicked = st.form_submit_button("로그인", type="primary")
    if _login_clicked:
        if _pw_input == APP_PASSWORD:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")
    st.stop()

# ══════════════════════════════════════════════
# 상수
# ══════════════════════════════════════════════
# ── 구글 스프레드시트 ID ──
SHEET1_ID = "1gIhArPlLBJ9fwlaqXtZWxiKlSK9hbRuz6HcDw_Yf7Is"   # 상품별 공급량 실적
SHEET2_ID = "13HrIz6OytYDykXeXzXJ02I6XbaKin1YaKBoO2kBd6Bs"   # 일별 기온/공급량
SHEET3_ID = "1-8RIPIkjnVXxoh5QJs6598nnHkWOGmrO655jr3b3g04"   # 상품별 판매량 실적
SHEET4_ID = "1a_3OgmZxJvKw2GxsH_QIXdGNqWcwgpZPb2sKUQAI0vE"   # 사업계획 실적 추정(2026년)
SUPPLY_PLAN_SHEET_ID = "1PSzKts5lL_zNNi_vfKlW1CdNZasTA-jBj_UCNEtu-x0"   # 상품별공급량계획 (2026 추정실적 포함)

SHEET1_URL = f"https://docs.google.com/spreadsheets/d/{SHEET1_ID}/export?format=csv&gid=0"
SHEET2_URL = f"https://docs.google.com/spreadsheets/d/{SHEET2_ID}/export?format=csv&gid=0"
SHEET3_URL = f"https://docs.google.com/spreadsheets/d/{SHEET3_ID}/export?format=csv&gid=0"
SHEET4_URL = f"https://docs.google.com/spreadsheets/d/{SHEET4_ID}/export?format=csv&gid=0"
SUPPLY_PLAN_SHEET_URL = f"https://docs.google.com/spreadsheets/d/{SUPPLY_PLAN_SHEET_ID}/export?format=csv&gid=0"
SUPPLY_PLAN_UNIT_TO_MJ = 1000  # 상품별공급량계획 시트 단위: GJ → MJ 변환

# ── 상품 목록 (Sheet 1 기준) ──
HOUSING_PRODUCTS = ["취사용", "개별난방용", "중앙난방용", "자가열전용"]
OTHER_PRODUCTS   = ["일반용", "냉난방공조용", "업무난방용", "산업용",
                    "수송용", "열병합용", "연료전지용", "열전용설비용", "주한미군"]
PRODUCT_LIST     = HOUSING_PRODUCTS + OTHER_PRODUCTS
N_HOUSING = len(HOUSING_PRODUCTS)
N_OTHER   = len(OTHER_PRODUCTS)
BIO_SKIP_AFTER_N_OTHER = 5   # 수송용 다음에 BIO가스 행 건너뛰기
DATA_START_COL  = 3           # 상품별분배 데이터 시작열 (D열=3)

# ── 테이블 제목 검색 키워드 (Sheet 1) ──
SUPPLY_TITLE_VARIANTS = ["상품별 분배", "상품별분배"]

# ── 판매량 상품 매핑 (Sheet 3 → Sheet 1 이름) ──
SALES_TO_SUPPLY_NAME = {"냉방용": "냉난방공조용"}  # Sheet 3에서 '냉방용' = Sheet 1 '냉난방공조용'

# ── 공급량 → 판매량 상품 매핑 (Sheet 1 이름 → Sheet 3 이름) ──
SUPPLY_TO_SALES_NAME = {
    "취사용": "취사용",
    "개별난방용": "개별난방용",
    "중앙난방용": "중앙난방용",
    "자가열전용": "자가열전용",
    "일반용": "일반용",
    "냉난방공조용": "냉방용",
    "업무난방용": "업무난방용",
    "산업용": "산업용",
    "수송용": "수송용(CNG)",
    "열병합용": "열병합용",
    "연료전지용": "연료전지용",
    "열전용설비용": "열전용설비용",
    "주한미군": "주한미군",
}

MONTH_KR = [f"{m}월" for m in range(1, 13)]

# ══════════════════════════════════════════════
# 스타일
# ══════════════════════════════════════════════
st.markdown("""
<style>
h1 { color: #1a3c5e; border-bottom: 3px solid #1F5FBF; padding-bottom: 0.3rem; }
.sub { font-size:1.05rem; font-weight:600; color:#2c5f8a; margin:1rem 0 0.3rem 0; }
.info-box {
    background:#f4f8fc; border-radius:8px; padding:0.9rem 1.4rem;
    margin-bottom:1rem; border-left:4px solid #2c5f8a;
    font-size:0.92rem; line-height:1.8;
}
table.centered-table { width:100%; table-layout:fixed; }
table.centered-table th, table.centered-table td { text-align:center !important; }
table.centered-table.gray-head thead th { background:#E5E7EB !important; }
/* 사이드바 메뉴 스타일 */
section[data-testid="stSidebar"] .stRadio > label { font-weight: 600; }
section[data-testid="stSidebar"] .stRadio > div { gap: 0.2rem; }
/* 예측 연도 multiselect chip 스타일 (푸른색) */
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background-color: #E8F1FD !important;
    border: 1.5px solid #5B96E8 !important;
    color: #1F4E8C !important;
    border-radius: 16px !important;
    font-weight: 600 !important;
}
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] span {
    color: #1F4E8C !important;
}
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] svg {
    fill: #1F4E8C !important;
}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #1F5FBF !important; border-color: #1F5FBF !important; color: #fff !important;
}
button[data-testid="stBaseButton-primary"] p { color: #fff !important; }
</style>
""", unsafe_allow_html=True)


# ── 공통 그래프 레이아웃 ──
CHART_LAYOUT = dict(
    font=dict(family="Pretendard, -apple-system, sans-serif", size=13),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=50, b=50, l=60, r=30),
    hovermode="x unified",
    legend=dict(
        orientation="h", yanchor="bottom", y=-0.18,
        xanchor="center", x=0.5,
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="rgba(0,0,0,0.1)", borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        showgrid=False, showline=True,
        linecolor="rgba(0,0,0,0.15)", linewidth=1,
        tickfont=dict(size=12),
    ),
    yaxis=dict(
        showgrid=True, gridcolor="rgba(0,0,0,0.06)", gridwidth=1,
        showline=False, zeroline=False,
        tickfont=dict(size=12),
    ),
)

# ══════════════════════════════════════════════
# 데이터 로드 함수
# ══════════════════════════════════════════════

DEFAULT_TRAIN_YEAR_MIN, DEFAULT_TRAIN_YEAR_MAX = 2019, 2025

def default_train_years(years):
    """학습 연도 multiselect 공통 기본값: 2019~2025년 (해당 연도가 없으면 최근 3개년)."""
    ys = [y for y in years if DEFAULT_TRAIN_YEAR_MIN <= y <= DEFAULT_TRAIN_YEAR_MAX]
    if ys: return ys
    return list(years[-3:]) if len(years) >= 3 else list(years)


def _find_row_containing(raw, text_variants, search_cols=(0, 1, 2, 3)):
    """raw(DataFrame, header=None)에서 텍스트 포함 행 찾기"""
    max_col = min(raw.shape[1], max(search_cols) + 1)
    for r in range(len(raw)):
        for c in range(max_col):
            val = raw.iat[r, c]
            if pd.isna(val):
                continue
            for t in text_variants:
                if t in str(val):
                    return r
    return None


def _extract_supply_table(raw):
    title_idx = _find_row_containing(raw, SUPPLY_TITLE_VARIANTS)
    if title_idx is None:
        return None, "상품별 분배 테이블을 찾을 수 없습니다."
    header_idx = title_idx + 1
    housing_rows = [header_idx + i for i in range(1, N_HOUSING + 1)]
    subtotal1_row = header_idx + N_HOUSING + 1
    other_before = [subtotal1_row + i for i in range(1, BIO_SKIP_AFTER_N_OTHER + 1)]
    bio_row = subtotal1_row + BIO_SKIP_AFTER_N_OTHER + 1
    n_after = N_OTHER - BIO_SKIP_AFTER_N_OTHER
    other_after = [bio_row + i for i in range(1, n_after + 1)]
    other_rows = other_before + other_after
    data_rows = housing_rows + other_rows
    dates = pd.to_datetime(raw.iloc[header_idx, DATA_START_COL:], errors="coerce")
    valid_cols = [i for i, d in enumerate(dates) if pd.notna(d)]
    dates_valid = dates.iloc[valid_cols]
    if len(valid_cols) == 0:
        return None, "헤더 행에서 날짜를 인식하지 못했습니다."
    result = {}
    for idx, row_i in enumerate(data_rows):
        if row_i >= len(raw):
            continue
        product = PRODUCT_LIST[idx]
        vals = pd.to_numeric(
            raw.iloc[row_i, DATA_START_COL:].iloc[valid_cols]
            .astype(str).str.replace(",", ""), errors="coerce"
        ).values
        result[product] = vals
    df = pd.DataFrame(result, index=dates_valid)
    df.index.name = "날짜"
    return df, None


@st.cache_data(ttl=1800)
def load_sheet1_supply():
    try:
        resp = requests.get(SHEET1_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None)
    except Exception as e:
        return None, f"Sheet 1 로드 실패: {e}"
    df, err = _extract_supply_table(raw)
    if err:
        return None, err
    return df, None


@st.cache_data(ttl=1800)
def load_sheet2_temperature():
    try:
        resp = requests.get(SHEET2_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception as e:
        return None, f"Sheet 2 로드 실패: {e}"
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = None
    for c in raw.columns:
        if c in ["일자", "날짜", "date", "Date"]:
            date_col = c; break
    if date_col is None:
        return None, "Sheet 2에서 '일자' 열을 찾을 수 없습니다."
    temp_col = None
    for c in raw.columns:
        if "평균기온" in c or "기온" in c:
            temp_col = c; break
    if temp_col is None:
        return None, "Sheet 2에서 '평균기온' 열을 찾을 수 없습니다."
    supply_col = None
    for c in raw.columns:
        if "공급량" in c and "MJ" in c:
            supply_col = c; break
    df = pd.DataFrame()
    df["일자"] = pd.to_datetime(raw[date_col], errors="coerce")
    df["평균기온"] = pd.to_numeric(
        raw[temp_col].astype(str).str.replace(",", ""), errors="coerce")
    if supply_col:
        df["공급량_MJ"] = pd.to_numeric(
            raw[supply_col].astype(str).str.replace(",", ""), errors="coerce")
    for label in ["최저", "최고"]:
        for c in raw.columns:
            if label in c:
                df[label] = pd.to_numeric(
                    raw[c].astype(str).str.replace(",", ""), errors="coerce")
                break
    df = df.dropna(subset=["일자", "평균기온"]).sort_values("일자").reset_index(drop=True)
    df["연"] = df["일자"].dt.year
    df["월"] = df["일자"].dt.month
    df["일"] = df["일자"].dt.day
    return df, None


@st.cache_data(ttl=1800)
def load_sheet3_sales():
    try:
        resp = requests.get(SHEET3_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception as e:
        return None, f"Sheet 3 로드 실패: {e}"
    raw.columns = [str(c).strip() for c in raw.columns]
    if "연" not in raw.columns and "년" in raw.columns:
        raw.rename(columns={"년": "연"}, inplace=True)
    for c in raw.columns:
        if c not in ["일자", "날짜", "date"]:
            raw[c] = pd.to_numeric(
                raw[c].astype(str).str.replace(",", ""), errors="coerce")
    if "날짜" not in raw.columns and "일자" not in raw.columns:
        if "연" in raw.columns and "월" in raw.columns:
            raw["날짜"] = pd.to_datetime(
                raw["연"].astype(int).astype(str) + "-" +
                raw["월"].astype(int).astype(str) + "-01", errors="coerce")
    raw = raw.dropna(subset=["연", "월"]).reset_index(drop=True)
    raw["연"] = raw["연"].astype(int)
    raw["월"] = raw["월"].astype(int)
    return raw, None


@st.cache_data(ttl=1800)
def load_sheet4_plan_actuals():
    """사업계획 실적 추정(2026년) 스프레드시트에서 상품별 월별 실적 로드"""
    try:
        resp = requests.get(SHEET4_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None)
    except Exception as e:
        return None, f"Sheet 4 (사업계획 실적) 로드 실패: {e}"
    # 스프레드시트 구조 (CSV 열 인덱스):
    # col0=빈열(A), col1=비고(B), col2=상품(C), col3~14=1~12월(D~O), col15=소계(P)
    # 비고 열은 병합 셀이라 개별난방용 등 하위 행은 비어있음 → 상품명은 col2 사용
    result = {}  # {상품명: {월: 값}}
    for _, row in raw.iterrows():
        prod_name = str(row.iloc[2]).strip() if len(row) > 2 and pd.notna(row.iloc[2]) else ""
        if not prod_name or prod_name in ("상품", "소 계", "합 계", "소계", "합계"):
            continue
        monthly = {}
        for m in range(1, 13):
            col_idx = m + 2  # column 3=1월(D), column 4=2월(E), ..., column 14=12월(O)
            if col_idx < len(row):
                val = row.iloc[col_idx]
                if pd.notna(val):
                    try:
                        monthly[m] = float(str(val).replace(",", ""))
                    except ValueError:
                        pass
        if monthly:
            result[prod_name] = monthly
    return result, None


@st.cache_data(ttl=1800)
def load_plan_actual_est_2026():
    """상품별공급량계획 스프레드시트에서 '4. 2026년 추정실적' 섹션의 월별 데이터 로드
    구조: A열=그룹(병합셀), B열=상품명, C~N열=1~12월 (단위 GJ → ×1000 → MJ)
    반환: {상품명: {월: 값(MJ)}}, 에러메시지
    """
    try:
        resp = requests.get(SUPPLY_PLAN_SHEET_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None, dtype=str, keep_default_na=False)
    except Exception as e:
        return None, f"상품별공급량계획 시트 로드 실패: {e}"

    # '2026년 추정실적' 섹션 찾기 — 마지막(가장 아래) 매치 사용
    start_idx = None
    for i in range(len(raw)):
        found = False
        for j in range(min(5, raw.shape[1])):
            cell = str(raw.iat[i, j])
            if "2026" in cell and "추정실적" in cell:
                found = True
                break
        if not found:
            row_text = " ".join(str(raw.iat[i, j]) for j in range(min(5, raw.shape[1])))
            if "2026" in row_text and "추정실적" in row_text:
                found = True
        if found:
            start_idx = i

    if start_idx is None:
        return None, "'2026년 추정실적' 섹션을 찾을 수 없습니다."

    # '구분' 헤더 행 찾기 (start_idx 이후 5행 이내, A열 또는 B열)
    header_idx = start_idx
    for i in range(start_idx, min(start_idx + 5, len(raw))):
        col_a = str(raw.iat[i, 0]).strip()
        col_b = str(raw.iat[i, 1]).strip() if raw.shape[1] > 1 else ""
        if col_b == "구분" or col_a == "구분":
            header_idx = i
            break

    # 데이터 행: header_idx+1 부터 '합계' 행까지
    # A열(col0)=그룹(병합셀), B열(col1)=상품명, C~N열(col2~col13)=1~12월
    result = {}
    for i in range(header_idx + 1, len(raw)):
        col_a = str(raw.iat[i, 0]).strip()
        prod_name = str(raw.iat[i, 1]).strip() if raw.shape[1] > 1 else ""

        # 합계 행 감지
        if col_a == "합계" or prod_name == "합계":
            break
        if not prod_name and not col_a:
            continue
        # 소계 행 스킵
        if col_a == "소계" or prod_name == "소계":
            continue

        if not prod_name:
            # 독립 상품(산업용, 열병합용, 연료전지 등)은 A열에만 이름이 있고 B열이 비어있음
            prod_name = col_a

        # 상품명에서 "용" 뒤의 숫자 제거 (일반용1 → 일반용 등은 그대로 유지)
        # 소계/합계가 아닌 빈 행 스킵
        if not prod_name:
            continue

        monthly = {}
        for m in range(1, 13):
            col_idx = m + 1  # col2=C=1월, col3=D=2월, ..., col13=N=12월
            if col_idx < raw.shape[1]:
                val_str = str(raw.iat[i, col_idx]).replace(",", "").strip()
                try:
                    val = float(val_str)
                    if val != 0:
                        monthly[m] = val * SUPPLY_PLAN_UNIT_TO_MJ  # GJ → MJ
                except ValueError:
                    pass

        if monthly:
            # 상품명 정규화: forecast_app.py의 상품명과 매칭
            # 스프레드시트: "개별난방" → forecast_app: "개별난방용"
            name_map = {
                "취사": "취사용",
                "개별난방": "개별난방용",
                "중앙난방": "중앙난방용",
                "업무난방": "업무난방용",
                "냉난방": "냉난방공조용",
                "냉방": "냉난방공조용",
                "연료전지": "연료전지용",
                "CNG": "수송용",
                "BIO": "수송용",
            }
            # "일반용1", "일반용2" 등 → "일반용"
            if prod_name.startswith("일반용"):
                mapped = "일반용"
            else:
                mapped = name_map.get(prod_name, prod_name)
                # "용"이 이미 붙어있는 경우 그대로 사용
                if prod_name.endswith("용") and prod_name not in name_map:
                    mapped = prod_name

            # 같은 상품명으로 매핑되는 경우 월별 합산 (CNG+BIO → 수송용, 일반용1+일반용2 → 일반용)
            if mapped in result:
                for m, v in monthly.items():
                    result[mapped][m] = result[mapped].get(m, 0) + v
            else:
                result[mapped] = monthly

    return result, None


def get_monthly_avg_temp(temp_daily: pd.DataFrame) -> pd.DataFrame:
    return (
        temp_daily.groupby(["연", "월"])["평균기온"]
        .mean().reset_index()
        .rename(columns={"평균기온": "월평균기온"})
    )


def get_cooling_period_temp(temp_daily: pd.DataFrame) -> pd.DataFrame:
    """
    검침 기간 평균기온: 전월 16일~말일 + 당월 1일~15일.
    반환: DataFrame(columns=[연, 월, 검침기온])
    """
    rows = []
    for (y, m), _ in temp_daily.groupby(["연", "월"]):
        cur_half = temp_daily[
            (temp_daily["연"] == y) & (temp_daily["월"] == m) & (temp_daily["일"] <= 15)
        ]["평균기온"]
        if m == 1:
            py, pm = y - 1, 12
        else:
            py, pm = y, m - 1
        prev_half = temp_daily[
            (temp_daily["연"] == py) & (temp_daily["월"] == pm) & (temp_daily["일"] >= 16)
        ]["평균기온"]
        combined = pd.concat([prev_half, cur_half])
        if len(combined) >= 5:
            rows.append({"연": int(y), "월": int(m), "검침기온": combined.mean()})
    return pd.DataFrame(rows)


def get_cooling_period_daily_temps(temp_daily: pd.DataFrame) -> dict:
    """
    검침기간별 일별 기온 목록 (일별합산 예측용).
    반환: {(연, 월): np.array([일별 평균기온])}
    """
    result = {}
    for (y, m), _ in temp_daily.groupby(["연", "월"]):
        cur_half = temp_daily[
            (temp_daily["연"] == y) & (temp_daily["월"] == m) & (temp_daily["일"] <= 15)
        ]["평균기온"].dropna().values
        if m == 1:
            py, pm = y - 1, 12
        else:
            py, pm = y, m - 1
        prev_half = temp_daily[
            (temp_daily["연"] == py) & (temp_daily["월"] == pm) & (temp_daily["일"] >= 16)
        ]["평균기온"].dropna().values
        combined = np.concatenate([prev_half, cur_half])
        if len(combined) >= 5:
            result[(int(y), int(m))] = combined
    return result


def merge_supply_and_temp(supply_df, temp_monthly):
    flat = supply_df.copy()
    flat["연"] = flat.index.year
    flat["월"] = flat.index.month
    flat = flat.reset_index(drop=True)
    merged = flat.merge(temp_monthly, on=["연", "월"], how="inner")
    product_cols = [c for c in merged.columns if c in PRODUCT_LIST]
    merged = merged[merged[product_cols].sum(axis=1) > 0].reset_index(drop=True)
    return merged


# ══════════════════════════════════════════════
# Poly-3 모델 함수
# ══════════════════════════════════════════════

def fit_poly3(x_train, y_train, x_pred):
    m = (~np.isnan(x_train)) & (~np.isnan(y_train))
    x_tr, y_tr = x_train[m], y_train[m]
    x_pred = np.asarray(x_pred, dtype=float)
    if len(x_tr) < 4:
        return np.full_like(x_pred, np.nan, dtype=float), 0.0, None, None
    poly = PolynomialFeatures(degree=3, include_bias=False)
    Xtr = poly.fit_transform(x_tr.reshape(-1, 1))
    model = LinearRegression().fit(Xtr, y_tr)
    r2 = model.score(Xtr, y_tr)
    y_pred = np.full_like(x_pred, np.nan, dtype=float)
    valid = ~np.isnan(x_pred)
    if valid.any():
        y_pred[valid] = model.predict(poly.transform(x_pred[valid].reshape(-1, 1)))
    return y_pred, r2, model, poly


def poly_eq_text(model):
    if model is None:
        return ""
    c = model.coef_
    c1, c2, c3 = (c[0] if len(c) > 0 else 0,
                   c[1] if len(c) > 1 else 0,
                   c[2] if len(c) > 2 else 0)
    d = model.intercept_
    return f"y = {c3:+,.4f}x³ {c2:+,.4f}x² {c1:+,.4f}x {d:+,.4f}"


def predict_daily_avg(model, poly, daily_temps):
    if model is None or poly is None or daily_temps is None or len(daily_temps) == 0:
        return np.nan
    X = poly.transform(daily_temps.reshape(-1, 1))
    preds = model.predict(X)
    return float(np.mean(preds))


def recommend_train_ranges(merged_df, product, end_year=None):
    if end_year is None:
        end_year = int(merged_df["연"].max())
    min_year = int(merged_df["연"].min())
    actual = merged_df[merged_df["연"] == end_year][["월", "월평균기온", product]].dropna()
    if actual.empty or len(actual) < 3:
        return pd.DataFrame()
    x_actual = actual["월평균기온"].values.astype(float)
    y_actual = actual[product].values.astype(float)
    rows = []
    for sy in range(min_year, end_year):
        n_years = end_year - sy
        train = merged_df[
            (merged_df["연"] >= sy) & (merged_df["연"] < end_year)
        ][["월평균기온", product]].dropna()
        if len(train) < 12:
            rows.append({"시작연도": sy, "종료연도": end_year - 1,
                "기간": f"{sy}~{end_year - 1}", "추천연도": f"최근 {n_years}년", "R2": np.nan})
            continue
        x_tr = train["월평균기온"].values.astype(float)
        y_tr = train[product].values.astype(float)
        y_pred, _, _, _ = fit_poly3(x_tr, y_tr, x_actual)
        ss_res = np.sum((y_actual - y_pred) ** 2)
        ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rows.append({"시작연도": sy, "종료연도": end_year - 1,
            "기간": f"{sy}~{end_year - 1}", "추천연도": f"최근 {n_years}년",
            "R2": float(r2) if not np.isnan(r2) else np.nan})
    df = pd.DataFrame(rows)
    df = df.sort_values("R2", ascending=False, na_position="last").reset_index(drop=True)
    return df


def recommend_temp_period(merged_df, product, temp_daily, end_year=None,
                          fixed_train_years=3):
    if end_year is None:
        end_year = int(merged_df["연"].max())
    train_start = end_year - fixed_train_years
    train = merged_df[
        (merged_df["연"] >= train_start) & (merged_df["연"] < end_year)
    ][["월평균기온", product]].dropna()
    if len(train) < 12:
        return pd.DataFrame()
    x_tr = train["월평균기온"].values.astype(float)
    y_tr = train[product].values.astype(float)
    actual = merged_df[merged_df["연"] == end_year][["월", product]].dropna()
    if actual.empty or len(actual) < 3:
        return pd.DataFrame()
    y_actual = actual[product].values.astype(float)
    temp_by_ym = temp_daily.groupby(["연", "월"])["평균기온"].mean().reset_index()
    periods = [1, 2, 3, 5]
    results = []
    for n_years in periods:
        past_years = list(range(end_year - n_years, end_year))
        period_str = f"{min(past_years)}~{max(past_years)}" if len(past_years) > 1 else str(past_years[0])
        rec_label = f"과거 {n_years}년평균"
        past_temps = temp_by_ym[temp_by_ym["연"].isin(past_years)]
        if past_temps.empty:
            results.append({"기간": period_str, "추천연도": rec_label, "R2": np.nan}); continue
        avg_by_month = past_temps.groupby("월")["평균기온"].mean().reset_index()
        avg_by_month.rename(columns={"평균기온": "예측기온"}, inplace=True)
        compare = actual[["월"]].merge(avg_by_month, on="월", how="inner")
        if len(compare) < 3 or len(compare) != len(y_actual):
            results.append({"기간": period_str, "추천연도": rec_label, "R2": np.nan}); continue
        x_pred = compare["예측기온"].values.astype(float)
        y_pred, _, _, _ = fit_poly3(x_tr, y_tr, x_pred)
        ss_res = np.sum((y_actual - y_pred) ** 2)
        ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        results.append({"기간": period_str, "추천연도": rec_label, "R2": float(r2)})
    return pd.DataFrame(results)


# ══════════════════════════════════════════════
# 유틸
# ══════════════════════════════════════════════

def render_centered_table(df, float_cols=None, int_cols=None, pct_cols=None, index=False, extra_class=""):
    float_cols = float_cols or []; int_cols = int_cols or []; pct_cols = pct_cols or []
    show = df.copy()
    for c in float_cols:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{x:.2f}")
    for c in int_cols:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{int(round(x)):,}")
    for c in pct_cols:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{x:.4f}")
    st.markdown(show.to_html(index=index, classes=f"centered-table {extra_class}".strip()), unsafe_allow_html=True)


def _render_highlight_table(df, headers=None, pct_cols=None):
    pct_cols = pct_cols or []
    cols = list(df.columns)
    if headers is None:
        headers = cols
    html_rows = ""
    for _, row in df.iterrows():
        rank = row.iloc[0]
        if rank == 1:
            style = ' style="background-color:#e8f4fd; font-weight:bold;"'
        else:
            style = ""
        html_rows += f"<tr{style}>"
        for c in cols:
            v = row[c]
            if c in pct_cols:
                v = "" if pd.isna(v) else f"{float(v):.4f}"
            html_rows += f"<td>{v}</td>"
        html_rows += "</tr>"
    header_html = "".join(f"<th>{h}</th>" for h in headers)
    st.markdown(f"""
    <table class="centered-table">
    <thead><tr>{header_html}</tr></thead>
    <tbody>{html_rows}</tbody>
    </table>""", unsafe_allow_html=True)


def _make_scatter_chart(x_train, y_train, title, xlab, ylab, r2):
    _v = (~np.isnan(x_train)) & (~np.isnan(y_train))
    xv, yv = x_train[_v], y_train[_v]
    xx = np.linspace(xv.min() - 2, xv.max() + 2, 200)
    yy, _, _, _ = fit_poly3(xv, yv, xx)
    pred_tr, _, _, _ = fit_poly3(xv, yv, xv)
    resid_std = np.std(yv - pred_tr) if len(yv) > 1 else 0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xv, y=yv, mode="markers", name="학습 샘플",
        marker=dict(size=6, opacity=0.6, color="#3b82f6"),
        hovertemplate=f"{xlab}=%{{x:.1f}}<br>{ylab}=%{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", name="Poly-3 회귀",
        line=dict(color="#e8501a", width=2.5)))
    if resid_std > 0:
        fig.add_trace(go.Scatter(
            x=np.concatenate([xx, xx[::-1]]),
            y=np.concatenate([yy + 1.96 * resid_std, (yy - 1.96 * resid_std)[::-1]]),
            fill="toself", fillcolor="rgba(232,80,26,0.10)",
            line=dict(width=0), name="95% 신뢰구간"))
    fig.update_layout(**CHART_LAYOUT)
    fig.update_layout(
        title=dict(text=f"{title} (R²={r2:.4f})", font=dict(size=14, color="#1f2937")),
        xaxis_title=xlab, yaxis_title=ylab,
        margin=dict(t=50, b=70, l=60, r=30),
        legend=dict(orientation="h", yanchor="top", y=-0.13,
                    xanchor="center", x=0.5, font=dict(size=10)),
        height=420)
    return fig


def _poly3_eq_T(model):
    """Poly-3 모델 식을 'y = a·T³ - b·T² - c·T + d' 형태로 (천단위 콤마, 소수 1자리)."""
    c1, c2, c3 = model.coef_[0], model.coef_[1], model.coef_[2]
    d = model.intercept_
    eq = f"y = {'-' if c3 < 0 else ''}{abs(c3):,.1f}·T³"
    for v, sfx in ((c2, "·T²"), (c1, "·T"), (d, "")):
        eq += f" {'-' if v < 0 else '+'} {abs(v):,.1f}{sfx}"
    return eq


def md_safe_corr(text):
    """Streamlit 마크다운에서 '~' 두 개 사이가 취소선이 되지 않도록 이스케이프."""
    return str(text).replace("~", "\\~")


def fmt_years_corr(years):
    ys = sorted(int(y) for y in years)
    if len(ys) > 1 and ys == list(range(ys[0], ys[-1] + 1)):
        return f"{ys[0]}~{ys[-1]}년"
    return "·".join(str(y) for y in ys) + "년"


def make_temp_supply_corr_chart(x, y, xlab="기온(℃)", ylab="공급량(MJ)", ci_level=0.90, height=460,
                                marker_size=7):
    """
    기온–공급량 상관 산점도 + Poly-3 회귀선 + 신뢰구간(기본 90%) 밴드.
    신뢰구간은 회귀선(평균 예측값)의 구간: se = sqrt(s² · x0ᵀ(XᵀX)⁻¹x0), t분포 사용.
    반환: (fig, r2, 식 문자열)
    """
    m = (~np.isnan(x)) & (~np.isnan(y))
    xv, yv = np.asarray(x, float)[m], np.asarray(y, float)[m]
    if len(xv) < 5:
        return None, np.nan, ""
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X = poly.fit_transform(xv.reshape(-1, 1))
    model = LinearRegression().fit(X, yv)
    r2 = model.score(X, yv)

    xx = np.linspace(xv.min(), xv.max(), 200)
    XX = poly.transform(xx.reshape(-1, 1))
    yy = model.predict(XX)

    # 회귀선 신뢰구간 (OLS)
    n, k = X.shape[0], X.shape[1] + 1
    Xd = np.column_stack([np.ones(n), X])
    XXd = np.column_stack([np.ones(len(xx)), XX])
    resid = yv - model.predict(X)
    dof = max(n - k, 1)
    s2 = float(resid @ resid) / dof
    try:
        from scipy.stats import t as _t
        tval = float(_t.ppf(0.5 + ci_level / 2, dof))
    except Exception:
        tval = 1.645 if ci_level == 0.90 else 1.96
    cov = np.linalg.pinv(Xd.T @ Xd)
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", XXd, cov, XXd) * s2, 0))
    lo, hi = yy - tval * se, yy + tval * se

    ci_txt = f"{int(round(ci_level * 100))}% CI"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xv, y=yv, mode="markers", name="샘플",
        marker=dict(size=marker_size, opacity=0.55, color="#2f6fa8"),
        hovertemplate=f"{xlab}=%{{x:.1f}}<br>{ylab}=%{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=np.concatenate([xx, xx[::-1]]), y=np.concatenate([hi, lo[::-1]]),
        fill="toself", fillcolor="rgba(147,197,253,0.35)", line=dict(width=0),
        name=ci_txt, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=xx, y=yy, mode="lines", name="Poly-3",
        line=dict(color="#2ca02c", width=3),
        hovertemplate=f"{xlab}=%{{x:.1f}}<br>Poly-3=%{{y:,.0f}}<extra></extra>"))
    fig.update_layout(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=20, b=60, l=20, r=20),
        xaxis=dict(title=xlab, showline=True, linecolor="#333", zeroline=False,
                   gridcolor="rgba(0,0,0,0)", ticks="outside"),
        yaxis=dict(title=dict(text=ylab, standoff=12), tickformat=",", automargin=True,
                   showline=True, linecolor="#333",
                   zeroline=False, gridcolor="rgba(0,0,0,0)", rangemode="tozero", ticks="outside"),
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.01, font=dict(size=12)),
        hovermode="closest",
        dragmode="pan",   # 휠 확대 후 드래그로 이동
    )
    return fig, r2, _poly3_eq_T(model)


def _make_line_chart(traces_data, title, xlab, ylab, height=420):
    fig = go.Figure()
    for t in traces_data:
        line_kw = dict(color=t.get("color", "#2563eb"), width=t.get("width", 2.5))
        if t.get("dash"):
            line_kw["dash"] = t["dash"]
        scatter_kw = dict(
            x=t["x"], y=t["y"], name=t["name"],
            mode="lines+markers", line=line_kw,
            marker=dict(size=t.get("marker_size", 7)),
        )
        if t.get("customdata") is not None:
            scatter_kw["customdata"] = t["customdata"]
            extra = t.get("hover_extra", "")
            scatter_kw["hovertemplate"] = f"%{{x}} %{{y:,.0f}}{extra}<extra></extra>"
        else:
            scatter_kw["hovertemplate"] = f"%{{x}} %{{y:,.0f}}<extra></extra>"
        fig.add_trace(go.Scatter(**scatter_kw))
    fig.update_layout(**CHART_LAYOUT)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#1f2937")),
        xaxis_title=xlab, yaxis_title=ylab,
        yaxis_rangemode="tozero",
        margin=dict(t=50, b=70, l=60, r=30),
        legend=dict(orientation="h", yanchor="top", y=-0.13,
                    xanchor="center", x=0.5, font=dict(size=10)),
        height=height, dragmode="pan")
    return fig


# ══════════════════════════════════════════════
# 냉방용 사용량 분석 심화ver — Tab 3 전용
# ══════════════════════════════════════════════

LINE_COLORS = {
    '실제_공급량합계':     "#1f4e9c",
    '방법1_예측(정밀)':    "#2ecc71",
    '방법2_예측(단순)':    "#f39c12",
    '판매량_실적':       "#dc2626",
    '예측_판매량_v1':         "#66b2ff",
    '예측_판매량_v2':      "#f39c12",
    '예측_판매량_v3':      "#8e44ad",
    '판매량_계획':         "#f1948a",
    '검침기온':           "#059669",
}

SERIES_LABELS = {
    '판매량_실적':  '실적',
    '예측_판매량_v1':    '기존 단일 3차식',
    '예측_판매량_v2': '분리·3차식(참고)',
    '예측_판매량_v3': '분리·2차식',
    '판매량_계획':    '판매량 계획',
}



def render_line_chart(df, x_col, y_cols, height=420, title=None,
                      secondary_col=None, secondary_name=None, secondary_suffix="℃",
                      show_hdd_cdd=False):
    fig = go.Figure()
    for col in y_cols:
        if col not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[col], mode="lines+markers",
            name=SERIES_LABELS.get(col, col),
            line=dict(color=LINE_COLORS.get(col), width=2.2),
            marker=dict(size=5),
        ))
    has_secondary = secondary_col is not None and secondary_col in df.columns
    if has_secondary:
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[secondary_col], mode="lines+markers",
            name=secondary_name or secondary_col,
            line=dict(color=LINE_COLORS.get(secondary_col, "#059669"), width=2, dash="dot"),
            marker=dict(size=5, symbol="diamond"),
            yaxis="y2",
        ))
    layout_kwargs = dict(
        height=height,
        margin=dict(t=40 if title else 10, b=10, l=50, r=80 if (has_secondary and show_hdd_cdd) else (50 if has_secondary else 20)),
        hovermode="x unified",
        yaxis=dict(rangemode="tozero", tickformat=","),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    if has_secondary:
        layout_kwargs["yaxis2"] = dict(
            overlaying="y", side="right", showgrid=False,
            ticksuffix=secondary_suffix, title=None,
        )
    if title:
        layout_kwargs["title"] = title
    fig.update_layout(**layout_kwargs)

    if show_hdd_cdd and has_secondary:
        fig.add_shape(
            type="rect", xref="paper", yref="y2",
            x0=0, x1=1, y0=WINTER_T, y1=SUMMER_T,
            fillcolor="rgba(251, 191, 36, 0.10)",
            line=dict(width=0), layer="below",
        )
        fig.add_shape(
            type="line", xref="paper", yref="y2",
            x0=0, x1=1, y0=WINTER_T, y1=WINTER_T,
            line=dict(color="rgba(37, 99, 235, 0.55)", width=1.8, dash="dash"),
            layer="above",
        )
        fig.add_shape(
            type="line", xref="paper", yref="y2",
            x0=0, x1=1, y0=SUMMER_T, y1=SUMMER_T,
            line=dict(color="rgba(220, 38, 38, 0.55)", width=1.8, dash="dash"),
            layer="above",
        )
        fig.add_annotation(
            xref="paper", yref="y2", x=1.01, y=WINTER_T,
            text=f"HDD {WINTER_T:.0f}℃", showarrow=False,
            font=dict(size=10, color="rgba(37, 99, 235, 0.85)", family="sans-serif"),
            xanchor="left", yanchor="bottom",
        )
        fig.add_annotation(
            xref="paper", yref="y2", x=1.01, y=SUMMER_T,
            text=f"CDD {SUMMER_T:.0f}℃", showarrow=False,
            font=dict(size=10, color="rgba(220, 38, 38, 0.85)", family="sans-serif"),
            xanchor="left", yanchor="bottom",
        )
        mid_temp = (WINTER_T + SUMMER_T) / 2
        fig.add_annotation(
            xref="paper", yref="y2", x=0.5, y=mid_temp,
            text="⚠ 예측 불확실 구간",
            showarrow=False,
            font=dict(size=11, color="rgba(180, 130, 20, 0.7)", family="sans-serif"),
            bgcolor="rgba(255, 255, 255, 0.6)",
            borderpad=3,
        )

    st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))


def render_r2_mae_card(col, label, r2, mae, delta_r2=None):
    delta_html = ""
    if delta_r2 is not None:
        color = "#16a34a" if delta_r2 >= 0 else "#dc2626"
        arrow = "↑" if delta_r2 >= 0 else "↓"
        sign = "+" if delta_r2 >= 0 else ""
        delta_html = (f'<span style="font-size:0.82rem;color:{color};margin-left:0.4rem;">'
                      f'{arrow} {sign}{delta_r2:.4f}</span>')
    col.markdown(f"""
<div style="font-size:0.8rem;color:#666;margin-bottom:2px;">{label}</div>
<div style="font-size:1.9rem;font-weight:700;color:#1f2937;line-height:1.2;">
  {r2:.4f}{delta_html}
</div>
<div style="margin-top:4px;">
  <span style="font-size:1.4rem;font-weight:700;color:#166534;background-color:#dcfce7;
               padding:0.1em 0.5em;border-radius:0.4em;">MAE {mae:,.0f}</span>
</div>
""", unsafe_allow_html=True)


SALES_SHEET_URL = "https://docs.google.com/spreadsheets/d/1-8RIPIkjnVXxoh5QJs6598nnHkWOGmrO655jr3b3g04/export?format=csv&gid=0"
PLAN_SHEET_URL = "https://docs.google.com/spreadsheets/d/1zu2R21_P6z6yCeWz7yX1K6IYhj541hcr3IvCAaHLEQ8/export?format=csv&gid=0"

WINTER_T = 18.0
SUMMER_T = 26.0

@st.cache_data
def load_daily_temp_for_cooling():
    sheet_url = "https://docs.google.com/spreadsheets/d/13HrIz6OytYDykXeXzXJ02I6XbaKin1YaKBoO2kBd6Bs/export?format=csv&gid=0"
    try:
        df = pd.read_csv(sheet_url)
    except Exception as e:
        st.error(f"❌ 일별기온 구글시트 로드 오류: {e}")
        st.stop()

    col_list = df.columns.tolist()
    date_cols = [c for c in col_list if '날짜' in c or 'date' in c.lower() or 'Date' in c]
    DATE_COL = date_cols[0] if date_cols else col_list[0]
    temp_cols = [c for c in col_list if '평균기온' in c] or \
                [c for c in col_list if '기온' in c or 'temp' in c.lower()]
    TEMP_COL = temp_cols[0] if temp_cols else col_list[1]

    df['Date'] = pd.to_datetime(df[DATE_COL], errors='coerce')
    df = df.dropna(subset=['Date'])
    df['Year']  = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day']   = df['Date'].dt.day
    df[TEMP_COL] = pd.to_numeric(df[TEMP_COL], errors='coerce')
    df = df.dropna(subset=[TEMP_COL])
    return df[['Date', 'Year', 'Month', 'Day', TEMP_COL]].rename(columns={TEMP_COL: 'Avg_Temp'})


def compute_meter_reading_temp(daily_df):
    rows = []
    for (y, m), _ in daily_df.groupby(['Year', 'Month']):
        cur_half = daily_df[(daily_df['Year'] == y) & (daily_df['Month'] == m) &
                             (daily_df['Day'] <= 15)]['Avg_Temp']
        py, pm = (y - 1, 12) if m == 1 else (y, m - 1)
        prev_half = daily_df[(daily_df['Year'] == py) & (daily_df['Month'] == pm) &
                              (daily_df['Day'] >= 16)]['Avg_Temp']
        combined = pd.concat([prev_half, cur_half]).dropna()
        if len(combined) >= 5:
            rows.append({'Year': int(y), 'Month': int(m), '검침기온': combined.mean()})
    return pd.DataFrame(rows)


@st.cache_data
def load_cooling_sales():
    try:
        df = pd.read_csv(SALES_SHEET_URL)
    except Exception as e:
        st.error(f"❌ 판매량 구글시트 로드 오류: {e}")
        st.stop()

    col_list = df.columns.tolist()
    cooling_col = None
    for c in col_list:
        if '냉방' in c:
            cooling_col = c; break
    if cooling_col is None:
        st.error("판매량 시트에서 '냉방용' 컬럼을 찾을 수 없습니다.")
        st.stop()

    year_col  = '연' if '연' in col_list else ('Year' if 'Year' in col_list else col_list[1])
    month_col = '월' if '월' in col_list else ('Month' if 'Month' in col_list else col_list[2])

    out = df.rename(columns={year_col: 'Year', month_col: 'Month'})[['Year', 'Month', cooling_col]].copy()
    out[cooling_col] = pd.to_numeric(
        out[cooling_col].astype(str).str.replace(r'[^\d.\-]', '', regex=True), errors='coerce')
    out['Year']  = pd.to_numeric(out['Year'], errors='coerce')
    out['Month'] = pd.to_numeric(out['Month'], errors='coerce')
    out = out.dropna(subset=['Year', 'Month', cooling_col])
    out['Year']  = out['Year'].astype(int)
    out['Month'] = out['Month'].astype(int)
    out = out[out[cooling_col] > 0].reset_index(drop=True)
    return out.rename(columns={cooling_col: '판매량_실적'})


@st.cache_data
def load_cooling_plan():
    try:
        df = pd.read_csv(PLAN_SHEET_URL)
    except Exception as e:
        st.sidebar.warning(f"⚠️ 판매량 계획 시트 로드 실패: {e} (계획 비교 생략)")
        return None

    col_list = df.columns.tolist()
    plan_col = None
    for c in col_list:
        if '냉방' in c:
            plan_col = c; break
    if plan_col is None:
        st.sidebar.warning("판매량 계획 시트에서 '냉방용' 컬럼을 찾을 수 없어 계획 비교를 생략합니다.")
        return None

    year_col  = '연' if '연' in col_list else ('Year' if 'Year' in col_list else col_list[1])
    month_col = '월' if '월' in col_list else ('Month' if 'Month' in col_list else col_list[2])

    out = df.rename(columns={year_col: 'Year', month_col: 'Month'})[['Year', 'Month', plan_col]].copy()
    out[plan_col] = pd.to_numeric(
        out[plan_col].astype(str).str.replace(r'[^\d.\-]', '', regex=True), errors='coerce')
    out['Year']  = pd.to_numeric(out['Year'], errors='coerce')
    out['Month'] = pd.to_numeric(out['Month'], errors='coerce')
    out = out.dropna(subset=['Year', 'Month', plan_col])
    out['Year']  = out['Year'].astype(int)
    out['Month'] = out['Month'].astype(int)
    return out.rename(columns={plan_col: '판매량_계획'})


def fit_piecewise_seasonal_models(train_df, x_col='검침기온', y_col='판매량_실적', degree=3):
    winter_data = train_df[train_df[x_col] <= WINTER_T]
    summer_data = train_df[train_df[x_col] >= SUMMER_T]

    models = {'winter': None, 'summer': None}
    min_pts = degree + 1
    if len(winter_data) >= min_pts:
        mw = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())
        mw.fit(winter_data[[x_col]], winter_data[y_col])
        models['winter'] = mw
    if len(summer_data) >= min_pts:
        ms = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())
        ms.fit(summer_data[[x_col]], summer_data[y_col])
        models['summer'] = ms
    return models, winter_data, summer_data


def predict_piecewise_seasonal(models, x_values):
    x_arr = np.asarray(x_values, dtype=float)
    mw, ms = models.get('winter'), models.get('summer')
    w_at_boundary = float(mw.predict([[WINTER_T]])[0]) if mw is not None else None
    s_at_boundary = float(ms.predict([[SUMMER_T]])[0]) if ms is not None else None

    preds = np.full_like(x_arr, np.nan, dtype=float)
    for i, x in enumerate(x_arr):
        if np.isnan(x):
            continue
        if x <= WINTER_T:
            preds[i] = float(mw.predict([[x]])[0]) if mw is not None else np.nan
        elif x >= SUMMER_T:
            preds[i] = float(ms.predict([[x]])[0]) if ms is not None else np.nan
        else:
            if w_at_boundary is not None and s_at_boundary is not None:
                frac = (x - WINTER_T) / (SUMMER_T - WINTER_T)
                preds[i] = w_at_boundary * (1 - frac) + s_at_boundary * frac
            elif w_at_boundary is not None:
                preds[i] = w_at_boundary
            elif s_at_boundary is not None:
                preds[i] = s_at_boundary
    return preds


def poly_eq_str(coefs, intercept):
    n = len(coefs)
    parts = []
    for power in range(n, 0, -1):
        c = coefs[power - 1]
        parts.append(f"{c:+.2f}x^{power}" if power > 1 else f"{c:+.2f}x")
    parts.append(f"{intercept:+.0f}")
    eq = " ".join(parts)
    if eq.startswith("+"):
        eq = eq[1:]
    return f"y = {eq}"


def _dynamic_fmt(df, x_col):
    fmt = {}
    for c in df.columns:
        if c == x_col:
            continue
        if '오차율' in c or 'MAPE' in c:
            fmt[c] = "{:.1f}%"
        elif '기온' in c:
            fmt[c] = "{:.1f}℃"
        else:
            fmt[c] = "{:,.0f}"
    return fmt


def _apply_mae_toggle(df, x_col, use_abs):
    if not use_abs:
        return df
    out = df.copy()
    rename_map = {}
    for c in out.columns:
        if c == x_col:
            continue
        if '차이' in c:
            out[c] = out[c].abs()
            rename_map[c] = c.replace('차이', 'MAE')
        elif '오차율' in c:
            out[c] = out[c].abs()
            rename_map[c] = c.replace('오차율(%)', 'MAPE(%)')
    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def _ensure_baseline_cols(selected, target_col, plan_col='판매량_계획', has_plan=False):
    others = [c for c in selected if c not in (plan_col, target_col)]
    result = [plan_col] if has_plan else []
    result.append(target_col)
    result += others
    return result


_DIFF_TABLE_CSS = """
<style>
.difftbl-wrap { overflow-x:auto; border:1px solid #e2e8f0; border-radius:6px; margin-bottom:0.8rem; }
.difftbl { border-collapse:collapse; font-size:0.82rem;
           font-family:'Segoe UI','Noto Sans KR',sans-serif; }
.difftbl th {
    background:#f8fafc; color:#334155; padding:6px 10px; text-align:center;
    border:1px solid #e2e8f0; font-weight:600; white-space:normal;
    word-break:keep-all; min-width:120px; max-width:150px; line-height:1.3;
}
.difftbl td { padding:5px 10px; text-align:right; border:1px solid #eef1f5; white-space:nowrap; }
.difftbl th.difftbl-x, .difftbl td.difftbl-x { background:#eef2f7 !important; font-weight:600; }
.difftbl td.difftbl-x { text-align:center; }
.difftbl th.difftbl-target, .difftbl td.difftbl-target { background:#dbeafe !important; font-weight:600; }
.difftbl tr:hover td { background:#f8fafc; }
</style>
"""


def _fmt_diff_value(col, val):
    if val is None or val == "" or (isinstance(val, float) and pd.isna(val)):
        return "-"
    if '오차율' in col or 'MAPE' in col:
        return f"{val:.1f}%"
    if '\n기온' in col or col in ('월평균기온', '예상기온', '검침기온', '실제기온', '기온'):
        return f"{val:.1f}℃"
    try:
        return f"{val:,.0f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_x_value(val):
    if isinstance(val, float) and val == int(val):
        return str(int(val))
    return str(val)


def render_html_diff_table(df, x_col, target_col=None):
    cols = list(df.columns)

    def _cls(c):
        if c == x_col:
            return ' class="difftbl-x"'
        if target_col and c == target_col:
            return ' class="difftbl-target"'
        return ""

    hdr = "".join(f"<th{_cls(c)}>{c.replace(chr(10), '<br>')}</th>" for c in cols)
    body = ""
    for _, row in df.iterrows():
        cells = "".join(
            f"<td{_cls(c)}>{_fmt_x_value(row[c]) if c == x_col else _fmt_diff_value(c, row[c])}</td>" for c in cols)
        body += f"<tr>{cells}</tr>"

    st.markdown(f"""{_DIFF_TABLE_CSS}
<div class="difftbl-wrap">
<table class="difftbl">
<thead><tr>{hdr}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>""", unsafe_allow_html=True)


def _render_temp_table(df, x_col):
    """기온 전용 테이블 — 월 컬럼을 소수점 1자리로 표시."""
    cols = list(df.columns)

    def _cls(c):
        if c == x_col:
            return ' class="difftbl-x"'
        return ""

    def _fmt_temp(c, val):
        if c == x_col:
            return _fmt_x_value(val)
        if val is None or val == "" or (isinstance(val, float) and pd.isna(val)):
            return "-"
        try:
            return f"{float(val):.1f}"
        except (TypeError, ValueError):
            return str(val)

    hdr = "".join(f"<th{_cls(c)}>{c}</th>" for c in cols)
    body = ""
    for _, row in df.iterrows():
        cells = "".join(
            f"<td{_cls(c)}>{_fmt_temp(c, row[c])}</td>" for c in cols)
        body += f"<tr>{cells}</tr>"

    st.markdown(f"""{_DIFF_TABLE_CSS}
<div class="difftbl-wrap">
<table class="difftbl">
<thead><tr>{hdr}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>""", unsafe_allow_html=True)


def render_diff_table(df, x_col, target_col=None, key_prefix="tbl", show_mae=True):
    if show_mae:
        use_mae = st.checkbox("📌 차이를 절대값(MAE)으로 표시", key=f"{key_prefix}_mae_toggle")
        disp = _apply_mae_toggle(df, x_col, use_mae)
    else:
        disp = df
    render_html_diff_table(disp, x_col, target_col=target_col)


def render_yearly_diff_table(monthly_raw_df, target_col, selected_cols, key_prefix="tbl", target_label=None, show_mae=True):
    use_mae = False
    if show_mae:
        use_mae = st.checkbox("📌 차이를 절대값(MAE)으로 표시 — 월별 오차를 먼저 절대값화한 뒤 연평균",
                              key=f"{key_prefix}_mae_toggle")

    tmp = monthly_raw_df.copy()
    if 'Year' not in tmp.columns:
        tmp['Year'] = tmp['Year_Month'].str[:4].astype(int)

    cols = [c for c in selected_cols if c in tmp.columns]
    has_target = target_col in cols
    label = target_label or SERIES_LABELS.get(target_col, target_col)

    yearly_raw = tmp.groupby('Year')[cols].sum().reset_index()

    monthly_diff, monthly_pct = {}, {}
    if has_target:
        for c in cols:
            if c == target_col:
                continue
            monthly_diff[c] = tmp[c] - tmp[target_col]
            with np.errstate(divide='ignore', invalid='ignore'):
                monthly_pct[c] = np.where(tmp[c] != 0, (tmp[target_col] / tmp[c] - 1) * 100, np.nan)

    out = pd.DataFrame({'Year': yearly_raw['Year']})
    pending, target_seen = [], False

    def add_diff(c):
        if use_mae:
            out[f'{c}\n{label}대비MAE'] = pd.Series(monthly_diff[c], index=tmp.index).abs() \
                .groupby(tmp['Year']).mean().values
            out[f'{c}\n{label}대비MAPE(%)'] = pd.Series(monthly_pct[c], index=tmp.index).abs() \
                .groupby(tmp['Year']).mean().values
        else:
            diff_val = yearly_raw[c] - yearly_raw[target_col]
            out[f'{c}\n{label}대비차이'] = diff_val
            with np.errstate(divide='ignore', invalid='ignore'):
                out[f'{c}\n{label}대비오차율(%)'] = np.where(
                    yearly_raw[c] != 0, (yearly_raw[target_col] / yearly_raw[c] - 1) * 100, np.nan)

    for c in cols:
        out[c] = yearly_raw[c]
        if c == target_col:
            target_seen = True
            for pc in pending:
                add_diff(pc)
            continue
        if not has_target:
            continue
        if not target_seen:
            pending.append(c)
        else:
            add_diff(c)

    # 컬럼명을 SERIES_LABELS로 치환 (예측_판매량_v1 → 기존 단일 3차식 등)
    rename_map = {}
    for col_name in out.columns:
        new_name = col_name
        for raw_key, nice_label in SERIES_LABELS.items():
            if raw_key in new_name:
                new_name = new_name.replace(raw_key, nice_label)
        if new_name != col_name:
            rename_map[col_name] = new_name
    out_display = out.rename(columns=rename_map)
    target_display = SERIES_LABELS.get(target_col, target_col)
    render_html_diff_table(out_display, 'Year', target_col=target_display if target_display in out_display.columns else None)
    return out


def _build_diff_table(df, x_col, target_col, selected_cols, target_label=None):
    cols = [c for c in selected_cols if c in df.columns]
    has_target = target_col in cols
    label = target_label or SERIES_LABELS.get(target_col, target_col)

    out = pd.DataFrame({x_col: df[x_col]})
    pending_before_target = []
    target_seen = False

    def _add_diff(colname):
        out[f'{colname}\n{label}대비차이'] = df[colname] - df[target_col]
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f'{colname}\n{label}대비오차율(%)'] = np.where(
                df[colname] != 0, (df[target_col] / df[colname] - 1) * 100, np.nan)

    for c in cols:
        out[c] = df[c]
        if c == target_col:
            target_seen = True
            for pc in pending_before_target:
                _add_diff(pc)
            continue
        if not has_target:
            continue
        if not target_seen:
            pending_before_target.append(c)
        else:
            _add_diff(c)
    # 컬럼명을 SERIES_LABELS로 치환
    rename_map = {}
    for col_name in out.columns:
        new_name = col_name
        for raw_key, nice_label in SERIES_LABELS.items():
            if raw_key in new_name:
                new_name = new_name.replace(raw_key, nice_label)
        if new_name != col_name:
            rename_map[col_name] = new_name
    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def render_cooling_analysis():
    st.header("🧊 냉방용 사용량 분석 심화ver")
    st.markdown("- 전월16일부터 당월15일까지의 실제기온 평균 적용 (세 가지 모델 모두 공통)")

    with st.spinner("냉방용 데이터를 불러오는 중입니다..."):
        daily_temp_df = load_daily_temp_for_cooling()
        meter_temp_df = compute_meter_reading_temp(daily_temp_df)
        sales_df = load_cooling_sales()
        plan_df = load_cooling_plan()
        merged_cool = pd.merge(meter_temp_df, sales_df, on=['Year', 'Month'], how='inner')
        # GJ → MJ 변환 (×1000)
        merged_cool['판매량_실적'] = merged_cool['판매량_실적'] * 1000
        if plan_df is not None and '판매량_계획' in plan_df.columns:
            plan_df['판매량_계획'] = plan_df['판매량_계획'] * 1000
        merged_cool['Year_Month'] = merged_cool.apply(
            lambda r: f"{int(r['Year'])}-{int(r['Month']):02d}", axis=1)

    if merged_cool.empty:
        st.warning("실제기온과 판매량 데이터의 겹치는 기간이 없습니다.")
        st.stop()

    TARGET = '판매량_실적'
    all_years_cool = sorted(merged_cool['Year'].unique())

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🧊 냉방용 분석 설정**")
    train_years_c = st.sidebar.multiselect(
        "1. AI 학습 연도 선택 (냉방용)", options=all_years_cool,
        default=default_train_years(all_years_cool), key="cool_train_years")
    eval_years_c = st.sidebar.multiselect(
        "2. 과거 적합도 검증 연도 (냉방용)", options=all_years_cool,
        default=all_years_cool[-2:], key="cool_eval_years")
    max_year_c = int(merged_cool['Year'].max())
    future_year_options_c = list(range(max_year_c, max_year_c + 6))
    future_years_c = st.sidebar.multiselect(
        "3. 미래 시나리오 추정 연도 (냉방용)",
        options=future_year_options_c,
        default=[max_year_c + 1], key="cool_future_years")
    y_years_c = st.sidebar.slider(
        "4. 미래 예측기온 추정 기준 (최근 Y년 평균, 냉방용)",
        min_value=1, max_value=10, value=3, step=1, key="cool_y_years")

    if not train_years_c or not eval_years_c:
        st.warning("👈 좌측 패널에서 냉방용 학습/검증 연도를 선택해주세요.")
        st.stop()

    train_df_c = merged_cool[merged_cool['Year'].isin(train_years_c)]
    x_train_c = train_df_c[['검침기온']]
    y_train_c = train_df_c[TARGET]

    model_base = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), LinearRegression())
    model_base.fit(x_train_c, y_train_c)
    cb = model_base.named_steps['linearregression'].coef_
    ib = model_base.named_steps['linearregression'].intercept_

    models_cubic, winter_data_c3, summer_data_c3 = fit_piecewise_seasonal_models(
        train_df_c, x_col='검침기온', y_col=TARGET, degree=3)
    has_cubic_split_eq = models_cubic['winter'] is not None and models_cubic['summer'] is not None
    if has_cubic_split_eq:
        cw3 = models_cubic['winter'].named_steps['linearregression'].coef_
        iw3 = models_cubic['winter'].named_steps['linearregression'].intercept_
        cs3 = models_cubic['summer'].named_steps['linearregression'].coef_
        is3 = models_cubic['summer'].named_steps['linearregression'].intercept_

    st.markdown("---")
    item2_eq = ""
    if has_cubic_split_eq:
        item2_eq = f"동절기: ${poly_eq_str(cw3, iw3)}$  \n하절기: ${poly_eq_str(cs3, is3)}$"
    st.markdown(f"""
**1. 일반적인 3차 다항식 적용**
(여름, 겨울철 패턴 학습시 과대예측 발생 가능)
${poly_eq_str(cb, ib)}$

**2. 동절기/하절기 분리 (HDD {WINTER_T:.0f}℃ / CDD {SUMMER_T:.0f}℃ 기준온도 참고)**
{item2_eq}

**3. 추가 모델 (2차식)**
하절기는 학습 표본이 적어, 3차식 계수 불안정
""")

    models_final, winter_data_f, summer_data_f = fit_piecewise_seasonal_models(
        train_df_c, x_col='검침기온', y_col=TARGET, degree=2)

    if models_final['winter'] is None or models_final['summer'] is None:
        st.warning(
            f"동절기(≤{WINTER_T:.0f}℃, n={len(winter_data_f)}) 또는 "
            f"하절기(≥{SUMMER_T:.0f}℃, n={len(summer_data_f)}) 학습 데이터가 3건 미만이라 "
            "모델을 만들 수 없습니다. 학습 연도를 늘려주세요."
        )
        st.stop()

    cw = models_final['winter'].named_steps['linearregression'].coef_
    iw = models_final['winter'].named_steps['linearregression'].intercept_
    cs = models_final['summer'].named_steps['linearregression'].coef_
    isu = models_final['summer'].named_steps['linearregression'].intercept_
    r2_w = r2_score(winter_data_f[TARGET], models_final['winter'].predict(winter_data_f[['검침기온']]))
    r2_s = r2_score(summer_data_f[TARGET], models_final['summer'].predict(summer_data_f[['검침기온']]))

    col_w, col_s = st.columns(2)
    with col_w:
        st.info(f"""
**❄️ 동절기 모델 (실제기온 ≤ {WINTER_T:.0f}℃, n={len(winter_data_f)}, 2차식)**

학습 R² = {r2_w * 100:.2f}%

${poly_eq_str(cw, iw)}$
""")
    with col_s:
        st.info(f"""
**☀️ 하절기 모델 (실제기온 ≥ {SUMMER_T:.0f}℃, n={len(summer_data_f)}, 2차식)**

학습 R² = {r2_s * 100:.2f}%

${poly_eq_str(cs, isu)}$
""")
    st.caption(f"※ {WINTER_T:.0f}℃부터 {SUMMER_T:.0f}℃ 사이 구간은 두 모델의 경계값을 선형보간하여 연결(중복계상 방지) "
               f"· 기온 소스: 구글시트 일별 기온 → 검침기간(전월16일부터 당월15일까지) 평균 · 판매량 소스: 판매량 실적 시트 — 냉방용")

    with st.expander("🔎 실제기온 ↔ 냉방용 판매량 산점도 (학습 데이터)"):
        st.scatter_chart(train_df_c.rename(columns={'검침기온': '실제기온'}), x='실제기온', y=TARGET, height=380)

    # ═══ 과거 적합도 검증 ═══
    st.subheader("📊 과거 모델 적합도 검증 (냉방용, 단위: MJ)")
    eval_df_c = merged_cool[merged_cool['Year'].isin(eval_years_c)].copy()
    eval_df_c['예측_판매량_v1'] = model_base.predict(eval_df_c[['검침기온']])
    eval_df_c['예측_판매량_v3'] = predict_piecewise_seasonal(models_final, eval_df_c['검침기온'].values)

    has_plan_eval = False
    if plan_df is not None:
        eval_df_c = eval_df_c.merge(plan_df, on=['Year', 'Month'], how='left')
        has_plan_eval = eval_df_c['판매량_계획'].notna().any()

    valid_eval = eval_df_c['예측_판매량_v3'].notna()
    r2_base_eval = r2_score(eval_df_c.loc[valid_eval, TARGET], eval_df_c.loc[valid_eval, '예측_판매량_v1'])
    mae_base_eval = np.mean(np.abs(eval_df_c.loc[valid_eval, '예측_판매량_v1'] - eval_df_c.loc[valid_eval, TARGET]))
    r2_final_eval = r2_score(eval_df_c.loc[valid_eval, TARGET], eval_df_c.loc[valid_eval, '예측_판매량_v3'])
    mae_final_eval = np.mean(np.abs(eval_df_c.loc[valid_eval, '예측_판매량_v3'] - eval_df_c.loc[valid_eval, TARGET]))

    has_cubic_split = models_cubic['winter'] is not None and models_cubic['summer'] is not None
    if has_cubic_split:
        eval_df_c['예측_판매량_v2'] = predict_piecewise_seasonal(models_cubic, eval_df_c['검침기온'].values)
        r2_cubic_eval = r2_score(eval_df_c.loc[valid_eval, TARGET], eval_df_c.loc[valid_eval, '예측_판매량_v2'])
        mae_cubic_eval = np.mean(np.abs(eval_df_c.loc[valid_eval, '예측_판매량_v2'] - eval_df_c.loc[valid_eval, TARGET]))

    if has_plan_eval:
        valid_plan_eval = valid_eval & eval_df_c['판매량_계획'].notna()
        r2_plan_eval = r2_score(eval_df_c.loc[valid_plan_eval, TARGET], eval_df_c.loc[valid_plan_eval, '판매량_계획'])
        mae_plan_eval = np.mean(np.abs(eval_df_c.loc[valid_plan_eval, '판매량_계획'] - eval_df_c.loc[valid_plan_eval, TARGET]))

    monthly_eval_c = eval_df_c[['Year_Month', 'Year', 'Month', TARGET, '예측_판매량_v1', '예측_판매량_v3', '검침기온']].copy()
    if has_cubic_split:
        monthly_eval_c['예측_판매량_v2'] = eval_df_c['예측_판매량_v2']
    if has_plan_eval:
        monthly_eval_c['판매량_계획'] = eval_df_c['판매량_계획']

    all_series_eval = (['판매량_계획'] if has_plan_eval else []) + [TARGET, '예측_판매량_v1'] \
        + (['예측_판매량_v2'] if has_cubic_split else []) + ['예측_판매량_v3']

    metrics = []
    if has_plan_eval:
        metrics.append({"key": "plan", "label": "기존 계획(판매량_계획)", "r2": r2_plan_eval,
                        "mae": mae_plan_eval, "delta": None})
    metrics.append({"key": "base", "label": "기존 단일 3차식", "r2": r2_base_eval,
                    "mae": mae_base_eval, "delta": None})
    if has_cubic_split:
        metrics.append({"key": "cubic", "label": "분리·3차식 (참고)", "r2": r2_cubic_eval,
                        "mae": mae_cubic_eval, "delta": r2_cubic_eval - r2_base_eval})
    metrics.append({"key": "final", "label": "분리·2차식", "r2": r2_final_eval,
                    "mae": mae_final_eval, "delta": r2_final_eval - r2_base_eval})

    best_i = min(range(len(metrics)), key=lambda i: metrics[i]["mae"])
    mcols = st.columns(len(metrics))
    for i, m in enumerate(metrics):
        label = f'✅ {m["label"]}' if i == best_i else m["label"]
        render_r2_mae_card(mcols[i], label, m["r2"], m["mae"], delta_r2=m["delta"])

    show_temp_eval = st.checkbox("🌡️ 실제기온(전월16일부터 당월15일까지) 표시", key="eval_show_temp")
    render_line_chart(monthly_eval_c, 'Year_Month', all_series_eval, height=420,
                      secondary_col='검침기온' if show_temp_eval else None,
                      secondary_name='실제기온(℃)',
                      show_hdd_cdd=show_temp_eval)

    st.markdown("**📌 표에 표시할 항목 선택** (아래 연도별·월별 표에만 반영됩니다)")
    selected_eval = st.multiselect(
        "표시할 시리즈", options=all_series_eval, default=all_series_eval,
        format_func=lambda c: SERIES_LABELS.get(c, c), key="eval_series_select")
    if not selected_eval:
        st.info("표시할 항목을 1개 이상 선택해주세요. 우선 전체 항목을 표시합니다.")
        selected_eval = all_series_eval

    table_series_eval = _ensure_baseline_cols(selected_eval, TARGET, has_plan=has_plan_eval)

    st.markdown("**📆 연도별 실적 대비 차이 요약**")
    yearly_table_eval = render_yearly_diff_table(monthly_eval_c, TARGET, table_series_eval, key_prefix="eval_yearly")

    monthly_table_eval = _build_diff_table(monthly_eval_c, 'Year_Month', TARGET, table_series_eval)
    eval_target_display = SERIES_LABELS.get(TARGET, TARGET)
    st.markdown("**🗂️ 월별 상세 비교**")
    render_diff_table(monthly_table_eval, 'Year_Month',
                      target_col=eval_target_display if eval_target_display in monthly_table_eval.columns else TARGET,
                      key_prefix="eval_monthly")

    dl_eval1, dl_eval2 = st.columns(2)
    eval_info = f"# 학습연도: {', '.join(str(y) for y in sorted(train_years_c))}\n# 검증연도: {', '.join(str(y) for y in sorted(eval_years_c))}\n"
    with dl_eval1:
        csv_yearly_eval = (eval_info + yearly_table_eval.to_csv(index=False)).encode('utf-8-sig')
        st.download_button("📥 연도별 요약 다운로드", data=csv_yearly_eval,
                           file_name="냉방용_연도별요약.csv", mime="text/csv", key="dl_eval_yearly")
    with dl_eval2:
        csv_monthly_eval = (eval_info + monthly_table_eval.to_csv(index=False)).encode('utf-8-sig')
        st.download_button("📥 월별 상세 다운로드", data=csv_monthly_eval,
                           file_name="냉방용_과거적합도_검증리포트.csv", mime="text/csv", key="dl_eval_monthly")

    # ═══ 미래 시나리오 ═══
    st.markdown("---")
    st.subheader("🔮 미래 냉방용 판매량 추정 시나리오 (단위: MJ)")

    if future_years_c:
        N_roll_c = y_years_c
        all_meter_years = sorted(meter_temp_df['Year'].unique())

        temp_pool_c = {}
        for _, row in meter_temp_df[['Year', 'Month', '검침기온']].iterrows():
            temp_pool_c[(int(row['Year']), int(row['Month']))] = row['검침기온']

        actual_meter_years_set = set(int(y) for y in meter_temp_df['Year'].unique())
        all_pool_years_c = set(actual_meter_years_set)

        future_rows = []
        for y in sorted(future_years_c):
            for m in range(1, 13):
                future_rows.append({'Year': y, 'Month': m, '검침기온': np.nan})
        future_df_c = pd.DataFrame(future_rows)

        for idx in future_df_c.index:
            key = (int(future_df_c.loc[idx, 'Year']), int(future_df_c.loc[idx, 'Month']))
            if key in temp_pool_c:
                future_df_c.loc[idx, '검침기온'] = temp_pool_c[key]

        actual_months_cool = {}
        for fy in sorted(future_years_c):
            filled = future_df_c[(future_df_c['Year'] == fy) & future_df_c['검침기온'].notna()]
            actual_months_cool[fy] = sorted(int(m) for m in filled['Month'])

        rolling_year_map_c = {}
        for fy in sorted(future_years_c):
            fy = int(fy)
            missing_mask = (future_df_c['Year'] == fy) & future_df_c['검침기온'].isna()
            if not missing_mask.any():
                for _, row in future_df_c[future_df_c['Year'] == fy].iterrows():
                    ym = (fy, int(row['Month']))
                    if ym not in temp_pool_c and pd.notna(row['검침기온']):
                        temp_pool_c[ym] = row['검침기온']
                all_pool_years_c.add(fy)
                rolling_year_map_c[fy] = []
                continue

            ideal = list(range(fy - N_roll_c, fy))
            used = [y for y in ideal if y in all_pool_years_c]
            if len(used) < N_roll_c:
                before = sorted([y for y in all_pool_years_c if y < fy])
                used = before[-N_roll_c:] if len(before) >= N_roll_c else (before if before else sorted(all_pool_years_c))
            if not used:
                used = sorted(all_pool_years_c)
            rolling_year_map_c[fy] = used

            month_temps = {}
            for m in range(1, 13):
                vals = [temp_pool_c[(y, m)] for y in used if (y, m) in temp_pool_c]
                if vals:
                    month_temps[m] = sum(vals) / len(vals)

            future_df_c.loc[missing_mask, '검침기온'] = \
                future_df_c.loc[missing_mask, 'Month'].map(month_temps)

            for _, row in future_df_c[future_df_c['Year'] == fy].iterrows():
                ym = (fy, int(row['Month']))
                if ym not in temp_pool_c and pd.notna(row['검침기온']):
                    temp_pool_c[ym] = row['검침기온']
            all_pool_years_c.add(fy)

        if future_df_c['검침기온'].isna().any():
            overall_cool = meter_temp_df.groupby('Month')['검침기온'].mean()
            miss_c = future_df_c['검침기온'].isna()
            future_df_c.loc[miss_c, '검침기온'] = future_df_c.loc[miss_c, 'Month'].map(overall_cool)
        if future_df_c['검침기온'].isna().any():
            future_df_c['검침기온'] = future_df_c['검침기온'].fillna(meter_temp_df['검침기온'].mean())

        future_df_c['예측_판매량_v1'] = model_base.predict(future_df_c[['검침기온']])
        future_df_c['예측_판매량_v3'] = predict_piecewise_seasonal(models_final, future_df_c['검침기온'].values)
        if has_cubic_split:
            future_df_c['예측_판매량_v2'] = predict_piecewise_seasonal(models_cubic, future_df_c['검침기온'].values)
        future_df_c['Year_Month'] = future_df_c.apply(
            lambda r: f"{int(r['Year'])}-{int(r['Month']):02d}", axis=1)

        future_df_c = pd.merge(future_df_c, sales_df, on=['Year', 'Month'], how='left')
        has_actual = TARGET in future_df_c.columns and future_df_c[TARGET].notna().any()

        has_plan_future = False
        if plan_df is not None:
            future_df_c = pd.merge(future_df_c, plan_df, on=['Year', 'Month'], how='left')
            has_plan_future = future_df_c['판매량_계획'].notna().any()

        cap_parts_c = []
        for fy in sorted(future_years_c):
            fy = int(fy)
            actual_ms = actual_months_cool.get(fy, [])
            n_actual = len(actual_ms)
            total_m = len(future_df_c[future_df_c['Year'] == fy])
            roll_yrs = rolling_year_map_c.get(fy, [])
            if n_actual == total_m:
                cap_parts_c.append(f"{fy}년: 실측기온")
            elif n_actual > 0 and roll_yrs:
                max_m = max(actual_ms)
                yr_labels = [f"{y}(추정)" if y not in actual_meter_years_set else str(y) for y in roll_yrs]
                cap_parts_c.append(f"{fy}년: 1~{max_m}월 실측, {max_m+1}~12월 {','.join(yr_labels)}년 평균")
            elif roll_yrs:
                yr_labels = [f"{y}(추정)" if y not in actual_meter_years_set else str(y) for y in roll_yrs]
                cap_parts_c.append(f"{fy}년→{','.join(yr_labels)}년 평균")
        st.caption(f"🌡️ 예측기온 산출 (롤링 {N_roll_c}년 평균): " + " | ".join(cap_parts_c))

        agg_cols_fut = (['판매량_계획'] if has_plan_future else []) + ([TARGET] if has_actual else []) \
            + ['예측_판매량_v1'] + (['예측_판매량_v2'] if has_cubic_split else []) + ['예측_판매량_v3']

        show_temp_fut = st.checkbox("🌡️ 예측기온(전월16일부터 당월15일까지) 표시", key="future_show_temp")
        render_line_chart(future_df_c, 'Year_Month', agg_cols_fut, height=420,
                          secondary_col='검침기온' if show_temp_fut else None,
                          secondary_name='예측기온(℃)',
                          show_hdd_cdd=show_temp_fut)

        st.markdown("**📌 표에 표시할 항목 선택** (아래 연도별·월별 표에만 반영됩니다)")
        selected_fut = st.multiselect(
            "표시할 시리즈", options=agg_cols_fut, default=agg_cols_fut,
            format_func=lambda c: SERIES_LABELS.get(c, c), key="future_series_select")
        if not selected_fut:
            st.info("표시할 항목을 1개 이상 선택해주세요. 우선 전체 항목을 표시합니다.")
            selected_fut = agg_cols_fut

        future_target_col = TARGET if has_actual else '예측_판매량_v3'
        table_series_fut = _ensure_baseline_cols(selected_fut, future_target_col, has_plan=has_plan_future)

        st.markdown("**📆 연도별 시나리오 합산**")
        yearly_future_c = render_yearly_diff_table(
            future_df_c, future_target_col, table_series_fut, key_prefix="future_yearly")

        monthly_future_diff = _build_diff_table(future_df_c, 'Year_Month', future_target_col, table_series_fut)
        monthly_future_diff = monthly_future_diff.merge(
            future_df_c[['Year_Month', '검침기온']], on='Year_Month', how='left')
        cols_order = ['Year_Month', '검침기온'] + [c for c in monthly_future_diff.columns
                                                  if c not in ('Year_Month', '검침기온')]
        disp_future = monthly_future_diff[cols_order].rename(columns={'검침기온': '예측기온'})
        future_target_display = SERIES_LABELS.get(future_target_col, future_target_col)
        st.markdown("**🗂️ 월별 시나리오**")
        render_diff_table(disp_future, 'Year_Month',
                          target_col=future_target_display if future_target_display in disp_future.columns else None,
                          key_prefix="future_monthly")

        # 다운로드 CSV — 상단에 학습연도, 미래기온추정 연도 정보 추가
        info_line1 = f"# 학습연도: {', '.join(str(y) for y in sorted(train_years_c))}"
        info_line2 = f"# 미래기온추정 연도: {', '.join(str(y) for y in sorted(future_years_c))}"
        info_line3 = f"# 미래 예측기온 추정 기준: 최근 {y_years_c}년 평균"
        csv_header = info_line1 + "\n" + info_line2 + "\n" + info_line3 + "\n"
        csv_future_c = (csv_header + disp_future.to_csv(index=False)).encode('utf-8-sig')
        st.download_button("📥 냉방용 미래 시나리오 다운로드", data=csv_future_c,
                           file_name="냉방용_미래시나리오.csv", mime="text/csv")

        # ═══ 공급량 변환 (판매량 → 공급량) ═══
        st.markdown("---")
        st.subheader("📦 공급량 변환 (판매량 → 공급량, 단위: MJ)")
        st.markdown("""
        <div style="background:#eef6ff;padding:12px 16px;border-radius:8px;border-left:4px solid #3b82f6;margin-bottom:16px;font-size:0.92em;">
        예측된 냉방용 <b>판매량(MJ)</b>을 빌링팀 비율표를 적용하여 <b>공급량(MJ)</b>으로 역산합니다.<br>
        • 반영비율(104행) + 섹션2 월별 비율(left/right)을 모두 반영합니다.<br>
        • 비율표 구조상 정확한 역산이 불가능하여, <b>최적 근사치(±오차%)</b>를 산출합니다.
        </div>
        """, unsafe_allow_html=True)

        # ── 기본 비율표 (하드코딩) ──
        _default_ratio104 = [0.952, 0.999, 1.035, 1.058, 1.059, 1.052,
                             1.046, 1.051, 1.027, 1.052, 1.011, 1.005]
        _default_left     = [0.467, 0.619, 0.603, 0.542, 0.305, 0.436,
                             0.465, 0.489, 0.565, 0.631, 0.375, 0.469]
        _default_right    = [0.533, 0.381, 0.397, 0.458, 0.618, 0.564,
                             0.535, 0.511, 0.435, 0.369, 0.625, 0.531]

        # session_state에 저장된 업로드 비율이 있으면 사용
        if 'supply_ratio104' not in st.session_state:
            st.session_state['supply_ratio104'] = list(_default_ratio104)
        if 'supply_left' not in st.session_state:
            st.session_state['supply_left'] = list(_default_left)
        if 'supply_right' not in st.session_state:
            st.session_state['supply_right'] = list(_default_right)

        # 현재 적용 중인 비율표 표시 (스프레드시트 형태)
        with st.expander("📋 현재 적용 중인 비율표 (클릭하여 확인/변경)", expanded=False):
            _month_cols = [f"{m}월" for m in range(1, 13)]

            # 1) 반영비율 (104행)
            st.markdown("**1) 공급량-가스공사제출 판매량 비율 (104행)**")
            ratio104_row = {c: f"{v*100:.1f}%" for c, v in zip(_month_cols, st.session_state['supply_ratio104'])}
            ratio104_df = pd.DataFrame([ratio104_row], index=['반영비율'])
            st.dataframe(ratio104_df, use_container_width=True)

            # 2) 월별 공급량-판매량 비율 (냉난방공조용)
            st.markdown("**2) 월별 공급량-판매량 비율 — 냉난방공조용 (115행/130행)**")
            # 스프레드시트 형식: 공급량(M) / 판매량(M+1) 쌍
            header_pairs = []
            left_vals = {}
            right_vals = {}
            for m in range(12):
                m_next = (m + 1) % 12
                col_supply = f"공급량 {m+1}월"
                col_sales  = f"판매량 {m_next+1}월"
                header_pairs.extend([col_supply, col_sales])
                left_vals[col_supply] = f"{st.session_state['supply_left'][m]*100:.1f}%"
                right_vals[col_sales] = f"{st.session_state['supply_right'][m]*100:.1f}%"
                left_vals[col_sales] = ""
                right_vals[col_supply] = ""

            # 간결한 형태: Left/Right를 월별로 나란히 표시
            lr_data = {}
            for m in range(12):
                lr_data[f"{m+1}월 Left"] = f"{st.session_state['supply_left'][m]*100:.1f}%"
                lr_data[f"{m+1}월 Right"] = f"{st.session_state['supply_right'][m]*100:.1f}%"
            lr_df = pd.DataFrame([lr_data], index=['냉난방공조용'])
            st.dataframe(lr_df, use_container_width=True)

            # 비율표 업로드
            st.markdown("""
            <div style="background:#fff8e1;padding:10px 14px;border-radius:6px;border-left:4px solid #f59e0b;margin:8px 0;font-size:0.88em;">
            비율이 변경되면 아래에서 CSV 파일을 업로드하세요.<br>
            CSV 형식: <code>월, 반영비율, Left, Right</code> (12행, 헤더 포함)<br>
            예) <code>1, 0.952, 0.467, 0.533</code>
            </div>
            """, unsafe_allow_html=True)

            # 현재 비율표 다운로드 (템플릿 겸용)
            tmpl_df = pd.DataFrame({
                '월': list(range(1, 13)),
                '반영비율': st.session_state['supply_ratio104'],
                'Left': st.session_state['supply_left'],
                'Right': st.session_state['supply_right'],
            })
            tmpl_csv = tmpl_df.to_csv(index=False).encode('utf-8-sig')
            st.download_button("📥 현재 비율표 다운로드 (CSV 템플릿)", data=tmpl_csv,
                               file_name="비율표_템플릿.csv", mime="text/csv",
                               key="dl_ratio_template")

            uploaded_ratio = st.file_uploader("비율표 CSV 업로드", type=['csv'], key="upload_ratio_csv")
            if uploaded_ratio is not None:
                try:
                    ratio_up = pd.read_csv(uploaded_ratio)
                    # 컬럼명 정규화
                    ratio_up.columns = [c.strip() for c in ratio_up.columns]
                    cols_map = {}
                    for c in ratio_up.columns:
                        cl = c.lower().replace(' ', '')
                        if '반영' in c or 'ratio' in cl or '104' in c:
                            cols_map['반영비율'] = c
                        elif 'left' in cl or c == 'Left':
                            cols_map['Left'] = c
                        elif 'right' in cl or c == 'Right':
                            cols_map['Right'] = c
                        elif '월' in c or 'month' in cl:
                            cols_map['월'] = c
                    if len(ratio_up) == 12 and '반영비율' in cols_map and 'Left' in cols_map and 'Right' in cols_map:
                        new_r104 = ratio_up[cols_map['반영비율']].astype(float).tolist()
                        new_left = ratio_up[cols_map['Left']].astype(float).tolist()
                        new_right = ratio_up[cols_map['Right']].astype(float).tolist()

                        # 값 범위 검증 (0~2 사이)
                        all_vals = new_r104 + new_left + new_right
                        if all(0 < v < 2 for v in all_vals):
                            st.session_state['supply_ratio104'] = new_r104
                            st.session_state['supply_left'] = new_left
                            st.session_state['supply_right'] = new_right
                            st.success("✅ 비율표가 업데이트되었습니다! 아래 변환 버튼을 눌러 적용하세요.")
                        else:
                            st.error("⚠️ 비율값이 0~2 범위를 벗어났습니다. 확인해주세요.")
                    else:
                        st.error("⚠️ CSV 형식 오류: 12행 + 반영비율/Left/Right 컬럼이 필요합니다.")
                except Exception as e:
                    st.error(f"⚠️ 파일 읽기 오류: {e}")

            if st.button("🔄 기본 비율표로 초기화", key="btn_reset_ratio"):
                st.session_state['supply_ratio104'] = list(_default_ratio104)
                st.session_state['supply_left'] = list(_default_left)
                st.session_state['supply_right'] = list(_default_right)
                st.success("기본 비율표로 초기화되었습니다.")
                st.rerun()

        # 변환할 모델 선택
        convert_model_map = {'기존 단일 3차식': '예측_판매량_v1', '분리·2차식': '예측_판매량_v3'}
        if has_cubic_split:
            convert_model_map['분리·3차식(참고)'] = '예측_판매량_v2'
        convert_model_name = st.selectbox("변환할 모델 선택", list(convert_model_map.keys()),
                                           index=0, key="supply_convert_model")
        convert_col = convert_model_map[convert_model_name]

        if st.button("🔄 공급량 변환 실행", key="btn_supply_convert"):
            # ── session_state에서 비율표 로드 ──
            ratio104 = np.array(st.session_state['supply_ratio104'])
            left_r  = np.array(st.session_state['supply_left'])
            right_r = np.array(st.session_state['supply_right'])

            # 계수 행렬 구성: 판매량_M = 공급량_(M-1)×반영비율_(M-1)×right_(M-1) + 공급량_M×반영비율_M×left_M
            A_mat = np.zeros((12, 12))
            for m_idx in range(12):
                p_idx = (m_idx - 1) % 12
                A_mat[m_idx, p_idx] = ratio104[p_idx] * right_r[p_idx]
                A_mat[m_idx, m_idx] = ratio104[m_idx] * left_r[m_idx]
            A_inv = np.linalg.inv(A_mat)

            all_convert_results = []
            for fy in sorted(future_years_c):
                fy = int(fy)
                yr_data = future_df_c[future_df_c['Year'] == fy].sort_values('Month')
                if len(yr_data) < 12:
                    continue

                # 판매량 MJ 그대로 사용
                P_mj = yr_data[convert_col].values.astype(float)

                # 정확한 해 (음수 가능)
                S_exact = A_inv @ P_mj

                if np.all(S_exact >= 0):
                    S_opt = S_exact
                    epsilon_pct = 0.0
                else:
                    # 해석적 minimax 근사
                    neg_mask = S_exact < 0
                    sigma = np.where(neg_mask, -1.0, 1.0)
                    D_vec = A_inv @ (P_mj * sigma)

                    eps_lo = 0.0
                    eps_hi = float('inf')
                    feasible = True
                    for m_idx in range(12):
                        if S_exact[m_idx] < 0:
                            if D_vec[m_idx] > 0:
                                eps_lo = max(eps_lo, -S_exact[m_idx] / D_vec[m_idx])
                            else:
                                feasible = False
                                break
                        else:
                            if D_vec[m_idx] < 0:
                                eps_hi = min(eps_hi, S_exact[m_idx] / (-D_vec[m_idx]))

                    if feasible and eps_lo <= eps_hi:
                        epsilon = eps_lo * 1.0001
                        S_opt = S_exact + epsilon * D_vec
                        S_opt = np.maximum(S_opt, 0)
                        epsilon_pct = epsilon * 100
                    else:
                        S_opt = P_mj / (ratio104 * left_r)
                        epsilon_pct = -1

                # 검수 (정방향 계산)
                sales_check = A_mat @ S_opt

                for m_idx in range(12):
                    err_pct = (sales_check[m_idx] - P_mj[m_idx]) / P_mj[m_idx] * 100 if P_mj[m_idx] != 0 else 0
                    all_convert_results.append({
                        '연도': fy, '월': m_idx + 1,
                        'Year_Month': f"{fy}-{m_idx+1:02d}",
                        '예측 판매량(MJ)': round(P_mj[m_idx], 1),
                        '변환 공급량(MJ)': round(S_opt[m_idx], 0),
                        '검수 판매량(MJ)': round(sales_check[m_idx], 1),
                        '오차(%)': round(err_pct, 2),
                        '_epsilon': epsilon_pct,
                    })

            if all_convert_results:
                result_df = pd.DataFrame(all_convert_results)

                for fy in sorted(result_df['연도'].unique()):
                    yr_result = result_df[result_df['연도'] == fy]
                    eps_val = yr_result['_epsilon'].iloc[0]

                    if eps_val == 0:
                        st.success(f"✅ {fy}년: 정확한 역산 성공 (오차 0%)")
                    elif eps_val > 0:
                        st.info(f"📊 {fy}년: 최적 근사 (최대 오차 ±{eps_val:.2f}%)")
                    else:
                        st.warning(f"⚠️ {fy}년: 단순 비율 변환 적용 (해석적 해 불가)")

                    disp_cols = ['Year_Month', '예측 판매량(MJ)', '변환 공급량(MJ)',
                                 '검수 판매량(MJ)', '오차(%)']
                    disp = yr_result[disp_cols].copy()

                    # 합계행 추가
                    sum_row = pd.DataFrame([{
                        'Year_Month': '합계',
                        '예측 판매량(MJ)': disp['예측 판매량(MJ)'].sum(),
                        '변환 공급량(MJ)': disp['변환 공급량(MJ)'].sum(),
                        '검수 판매량(MJ)': disp['검수 판매량(MJ)'].sum(),
                        '오차(%)': round((disp['검수 판매량(MJ)'].sum() - disp['예측 판매량(MJ)'].sum())
                                        / disp['예측 판매량(MJ)'].sum() * 100, 2) if disp['예측 판매량(MJ)'].sum() != 0 else 0,
                    }])
                    disp = pd.concat([disp, sum_row], ignore_index=True)

                    # 숫자 포맷
                    for fc in ['예측 판매량(MJ)', '변환 공급량(MJ)', '검수 판매량(MJ)']:
                        disp[fc] = disp[fc].apply(lambda x: f"{x:,.0f}")
                    disp['오차(%)'] = disp['오차(%)'].apply(lambda x: f"{x:+.2f}%")

                    st.dataframe(disp, use_container_width=True, hide_index=True)

                # 다운로드 (CSV + Excel)
                dl_df = result_df[['Year_Month', '예측 판매량(MJ)',
                                   '변환 공급량(MJ)', '검수 판매량(MJ)', '오차(%)']].copy()
                info_cv = f"# 변환 모델: {convert_model_name}\n# 반영비율(104행) + 섹션2 비율표 적용\n"
                csv_cv = (info_cv + dl_df.to_csv(index=False)).encode('utf-8-sig')

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button("📥 공급량 변환 결과 CSV", data=csv_cv,
                                       file_name="공급량_변환결과.csv", mime="text/csv",
                                       key="dl_supply_csv")
                with col_dl2:
                    try:
                        import io
                        buf = io.BytesIO()
                        with pd.ExcelWriter(buf, engine='openpyxl') as ew:
                            dl_df.to_excel(ew, index=False, sheet_name='공급량변환')
                        buf.seek(0)
                        st.download_button("📥 공급량 변환 결과 Excel", data=buf.getvalue(),
                                           file_name="공급량_변환결과.xlsx",
                                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                           key="dl_supply_xlsx")
                    except Exception:
                        pass

    else:
        st.info("좌측에서 미래 시나리오 추정 연도를 선택하면 결과가 표시됩니다.")


# ══════════════════════════════════════════════
# Tab 5: 판매량 vs 공급량
# ══════════════════════════════════════════════

def build_sales_vs_supply_long(supply_df, sales_df):
    flat = supply_df.copy()
    flat["Year"] = flat.index.year
    flat["Month"] = flat.index.month
    flat = flat.reset_index(drop=True)
    rows = []
    for prod in PRODUCT_LIST:
        if prod not in flat.columns:
            continue
        sales_name = SUPPLY_TO_SALES_NAME.get(prod, prod)
        if sales_name not in sales_df.columns:
            continue
        for _, r in flat.iterrows():
            y, m = int(r["Year"]), int(r["Month"])
            supply_gj = r[prod] / 1000.0
            sale_row = sales_df[(sales_df["연"] == y) & (sales_df["월"] == m)]
            sale_val = sale_row[sales_name].values[0] if len(sale_row) > 0 else np.nan
            rows.append({"Year": y, "Month": m, "상품": prod,
                         "공급량": supply_gj, "판매량": sale_val})
    return pd.DataFrame(rows)


def render_sales_vs_supply(supply_df, sales_df):
    st.markdown("### ⚖️ 판매량 vs 공급량 비교")
    st.markdown("""
    <div class="info-box">
    <b>공급량</b>(Sheet1, MJ→GJ) vs <b>판매량</b>(Sheet3, GJ)을 같은 상품끼리 매칭하여 비교합니다.<br>
    공급량 = 도관 투입량 · 판매량 = 실제 요금 청구 기준
    </div>
    """, unsafe_allow_html=True)

    long_df = build_sales_vs_supply_long(supply_df, sales_df)
    if long_df.empty:
        st.warning("공급량과 판매량을 매칭할 수 있는 상품이 없습니다.")
        return

    prods_avail = sorted(long_df["상품"].unique(), key=lambda x: PRODUCT_LIST.index(x) if x in PRODUCT_LIST else 999)

    sv_prod = st.selectbox("상품 선택", options=prods_avail, index=0, key="sv_prod")
    prod_df = long_df[long_df["상품"] == sv_prod].copy()
    prod_df["Year_Month"] = prod_df["Year"].astype(str) + "-" + prod_df["Month"].astype(str).str.zfill(2)
    prod_df = prod_df.sort_values(["Year", "Month"])

    sv_years_avail = sorted(prod_df["Year"].unique().astype(int))

    sv_year_range = st.multiselect(
        "연도 선택 (비워두면 전체 기간)", options=sv_years_avail,
        default=sv_years_avail, key="sv_year_range")
    prod_df_f = prod_df[prod_df["Year"].isin(sv_year_range)] if sv_year_range else prod_df

    st.markdown(f"**📈 {sv_prod} — 공급량 vs 판매량 추세**")
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=prod_df_f["Year_Month"], y=prod_df_f["공급량"],
        mode="lines+markers", name="공급량",
        line=dict(color="#1e3a8a", width=2), marker=dict(size=4),
        hovertemplate="%{x} 공급량 %{y:,.0f} GJ<extra></extra>"))
    fig_trend.add_trace(go.Scatter(
        x=prod_df_f["Year_Month"], y=prod_df_f["판매량"],
        mode="lines+markers", name="판매량",
        line=dict(color="#38bdf8", width=2), marker=dict(size=4),
        hovertemplate="%{x} 판매량 %{y:,.0f} GJ<extra></extra>"))
    fig_trend.update_layout(**CHART_LAYOUT)
    fig_trend.update_layout(yaxis_title="물량 (GJ)", margin=dict(t=20, b=60), height=400)
    st.plotly_chart(fig_trend, use_container_width=True, config=dict(displaylogo=False))

    st.markdown("---")
    st.markdown("**📅 월별 비교 (특정 연도)**")

    sv_single_year = st.selectbox(
        "비교할 연도 선택", options=sv_years_avail,
        index=len(sv_years_avail) - 1, key="sv_single_year")

    single_df = prod_df[prod_df["Year"] == sv_single_year].copy()
    month_agg = single_df.groupby("Month")[["공급량", "판매량"]].sum().reset_index().sort_values("Month")
    month_labels = [f"{int(m)}월" for m in month_agg["Month"]]

    fig_month = go.Figure()
    fig_month.add_trace(go.Bar(
        x=month_labels, y=month_agg["공급량"], name="공급량",
        marker_color="#1e3a8a",
        hovertemplate="%{x} 공급량 %{y:,.0f} GJ<extra></extra>"))
    fig_month.add_trace(go.Bar(
        x=month_labels, y=month_agg["판매량"], name="판매량",
        marker_color="#38bdf8",
        hovertemplate="%{x} 판매량 %{y:,.0f} GJ<extra></extra>"))
    fig_month.update_layout(**CHART_LAYOUT)
    fig_month.update_layout(barmode="group", yaxis_title="물량 (GJ)",
                            margin=dict(t=20, b=60), height=380)
    st.plotly_chart(fig_month, use_container_width=True, config=dict(displaylogo=False))
    st.caption(f"{sv_single_year}년 {sv_prod}의 월별 공급량 vs 판매량 비교 그래프입니다.")

    with st.expander(f"🗂️ {sv_single_year}년 월별 상세 데이터"):
        tbl = month_agg.copy()
        tbl["차이(공급-판매)"] = tbl["공급량"] - tbl["판매량"]
        tbl["차이율(%)"] = ((tbl["공급량"] - tbl["판매량"]) / tbl["판매량"].replace(0, np.nan) * 100)
        tbl.insert(0, "월", [f"{int(m)}월" for m in tbl["Month"]])
        display_cols = ["월", "공급량", "판매량", "차이(공급-판매)", "차이율(%)"]
        def _fmt_sv(col, val):
            if val is None or (isinstance(val, float) and pd.isna(val)):
                return "-"
            if col == "차이율(%)":
                return f"{val:.1f}%"
            if col == "월":
                return str(val)
            try:
                return f"{val:,.0f}"
            except (TypeError, ValueError):
                return str(val)
        hdr = "".join(f"<th>{c}</th>" for c in display_cols)
        body = ""
        for _, row in tbl.iterrows():
            cells = "".join(f"<td>{_fmt_sv(c, row[c])}</td>" for c in display_cols)
            body += f"<tr>{cells}</tr>"
        st.markdown(f"""{_DIFF_TABLE_CSS}
<div class="difftbl-wrap">
<table class="difftbl">
<thead><tr>{hdr}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# Tab 6: 개별난방용 Simulation
# ══════════════════════════════════════════════

def _compute_temp_scenarios(temp_monthly, all_years, pred_year, prev_3yr_estimates=None, temp_col="월평균기온"):
    """
    기온 시나리오 5가지를 계산한다.
    공급량 예측 검증 탭과 동일한 롤링 평균 + 누적 추정 로직 사용.

    all_years: 전체 실적 연도 리스트
    pred_year: 예측 대상 연도
    prev_3yr_estimates: 이전 pred_year들의 3년평균 추정 결과 dict
                        {연도: {월: 기온}} — 롤링 3년평균 계산에 사용

    반환: dict {시나리오명: {월: 기온}}
    1) 3년 평균: pred_year 직전 3개년 월별 평균 (롤링 — 이전 추정값 포함)
    2) Max,min제외: 완성된 데이터에서 월별 최대·최소 제거 후 평균
    3) 전년도 기온: pred_year - 1 연도의 실제/추정 기온
    4) 이상기온 제외: 완성된 데이터에서 IQR 방식 이상치 제거 후 평균
    5) 추세반영기온: max/min 제거 + 선형추세 외삽
    """
    if prev_3yr_estimates is None:
        prev_3yr_estimates = {}
    from datetime import date as _date
    _today = _date.today()
    current_year = _today.year
    current_month = _today.month

    # 2020년 이후 연도만 사용
    filtered_years = [y for y in all_years if y >= 2020]

    # ── temp_pool 구축 (공급량 예측 검증과 완전히 동일) ──
    # temp_monthly에 
