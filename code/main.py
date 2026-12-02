 
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ==========================================
# 페이지 설정
# ==========================================

st.set_page_config(
    page_title="KBO 투수력 회귀분석",
    page_icon="⚾",
    layout="wide"
)

st.title("⚾ KBO 구단 투수력 분석")
st.subheader("1군·2군 ERA와 승수의 상관관계 및 회귀분석")

st.write(
    "2024~2026년 KBO 1군 기록과 2026년 퓨처스리그 기록을 "
    "활용하여 ERA와 승수의 관계를 분석하고, "
    "선형회귀 모델로 예상 승수를 계산합니다."
)

# ==========================================
# 1. 1군 데이터
# ==========================================

records = [
    # 2024
    [87, 2, 55, 4.40, "KIA", 2024],
    [78, 2, 64, 4.68, "삼성", 2024],
    [76, 2, 66, 4.63, "LG", 2024],
    [74, 2, 68, 4.82, "두산", 2024],
    [72, 2, 70, 5.11, "KT", 2024],
    [72, 2, 70, 5.25, "SSG", 2024],
    [66, 4, 74, 5.05, "롯데", 2024],
    [66, 2, 76, 4.98, "한화", 2024],
    [61, 2, 81, 5.00, "NC", 2024],
    [58, 0, 86, 5.16, "키움", 2024],

    # 2025
    [85, 3, 56, 3.79, "LG", 2025],
    [83, 4, 57, 3.55, "한화", 2025],
    [75, 4, 65, 3.63, "SSG", 2025],
    [74, 2, 68, 4.12, "삼성", 2025],
    [71, 6, 67, 4.82, "NC", 2025],
    [71, 5, 68, 4.09, "KT", 2025],
    [66, 6, 72, 4.75, "롯데", 2025],
    [65, 4, 75, 4.66, "KIA", 2025],
    [61, 6, 77, 4.30, "두산", 2025],
    [47, 4, 93, 5.39, "키움", 2025],

    # 2026
    [83, 3, 58, 4.31, "삼성", 2026],
    [90, 5, 49, 4.14, "KT", 2026],
    [79, 2, 63, 4.27, "KIA", 2026],
    [78, 1, 65, 4.81, "LG", 2026],
    [73, 5, 66, 3.86, "두산", 2026],
    [65, 5, 74, 5.16, "SSG", 2026],
    [64, 3, 77, 4.72, "롯데", 2026],
    [64, 2, 78, 4.79, "NC", 2026],
    [57, 4, 83, 5.26, "한화", 2026],
    [50, 4, 90, 5.30, "키움", 2026]
]

first_df = pd.DataFrame(
    records,
    columns=["승수", "무승부", "패수", "ERA", "팀명", "연도"]
)

first_df["구분"] = "1군"
first_df["표시명"] = first_df["팀명"] + "1"

# ==========================================
# 2. 퓨처스리그 데이터
# ==========================================

futures_records = [
    ["울산웨일즈", 58, 3.81, "남부"],
    ["NC", 58, 3.98, "남부"],
    ["KT", 46, 4.70, "남부"],
    ["롯데", 54, 4.94, "남부"],
    ["KIA", 43, 5.23, "남부"],
    ["삼성", 42, 5.76, "남부"],
    ["상무", 62, 4.23, "북부"],
    ["한화", 55, 4.37, "북부"],
    ["LG", 50, 4.66, "북부"],
    ["두산", 45, 5.31, "북부"],
    ["SSG", 41, 5.48, "북부"],
    ["고양", 43, 5.57, "북부"]
]

second_df = pd.DataFrame(
    futures_records,
    columns=["팀명", "승수", "ERA", "리그"]
)

second_df["연도"] = 2026
second_df["구분"] = "2군"
second_df["표시명"] = second_df["팀명"] + "2"

# ==========================================
# 3. 분석 설정
# ==========================================

st.sidebar.header("📊 분석 설정")

season = st.sidebar.selectbox(
    "1군 분석 시즌",
    ["전체 시즌", 2024, 2025, 2026]
)

if season == "전체 시즌":
    selected_first = first_df.copy()
else:
    selected_first = first_df[
        first_df["연도"] == season
    ].copy()

# ==========================================
# 4. 주요 기록
# ==========================================

st.header("1. 1군 구단 기록")

c1, c2, c3 = st.columns(3)

c1.metric("분석 기록", f"{len(selected_first)}개")
c2.metric("평균 ERA", f"{selected_first['ERA'].mean():.2f}")
c3.metric("평균 승수", f"{selected_first['승수'].mean():.1f}승")

st.dataframe(
    selected_first[
        ["표시명", "연도", "ERA", "승수", "무승부", "패수"]
    ],
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 5. 상관관계 그래프 함수
# ==========================================

def make_correlation_graph(data, title, first_team=False):

    fig = go.Figure()

    if first_team:
        for year in sorted(data["연도"].unique()):

            part = data[data["연도"] == year]

            fig.add_trace(go.Scatter(
                x=part["ERA"],
                y=part["승수"],
                mode="markers+text",
                name=str(year),
                text=part["표시명"],
                textposition="top center",
                marker=dict(size=10),
            ))
    else:
        normal = data[data["팀명"] != "울산웨일즈"]
        ulsan = data[data["팀명"] == "울산웨일즈"]

        fig.add_trace(go.Scatter(
            x=normal["ERA"],
            y=normal["승수"],
            mode="markers+text",
            name="2군 구단",
            text=normal["표시명"],
            textposition="top center",
            marker=dict(size=12, color="#FF9933")
        ))

        fig.add_trace(go.Scatter(
            x=ulsan["ERA"],
            y=ulsan["승수"],
            mode="markers+text",
            name="울산웨일즈",
            text=["울산웨일즈2 ★"],
            textposition="top center",
            marker=dict(
                size=22,
                color="#39FF14",
                line=dict(color="#168000", width=2)
            )
        ))

    corr = data["ERA"].corr(data["승수"])

    if data["ERA"].nunique() > 1:
        slope, intercept = np.polyfit(
            data["ERA"],
            data["승수"],
            1
        )

        x_line = np.linspace(
            data["ERA"].min(),
            data["ERA"].max(),
            100
        )

        fig.add_trace(go.Scatter(
            x=x_line,
            y=slope * x_line + intercept,
            mode="lines",
            name="전체적인 경향",
            line=dict(dash="dash", color="#55B9FF")
        ))

    fig.update_layout(
        title=title,
        xaxis_title="평균자책점(ERA)",
        yaxis_title="승수(W)",
        height=520
    )

    return fig, corr


# ==========================================
# 6. 1군 상관관계
# ==========================================

st.divider()
st.header("2. 1군 ERA와 승수의 상관관계")

fig1, corr1 = make_correlation_graph(
    selected_first,
    "1군 ERA와 승수의 관계",
    True
)

st.plotly_chart(fig1, use_container_width=True)

st.metric("1군 상관계수", f"{corr1:.3f}")

# ==========================================
# 7. 2군 상관관계
# ==========================================

st.divider()
st.header("3. 퓨처스리그 ERA와 승수의 상관관계")

fig2, corr2 = make_correlation_graph(
    second_df,
    "퓨처스리그 ERA와 승수의 관계",
    False
)

st.plotly_chart(fig2, use_container_width=True)

st.metric("2군 상관계수", f"{corr2:.3f}")

# ==========================================
# 8. 통합 비교 그래프
# ==========================================

st.divider()
st.header("4. 1군과 2군 통합 비교")

first_2026 = first_df[
    first_df["연도"] == 2026
]

fig3 = go.Figure()

fig3.add_trace(go.Scatter(
    x=first_2026["ERA"],
    y=first_2026["승수"],
    mode="markers+text",
    name="1군",
    text=first_2026["표시명"],
    textposition="top center",
    marker=dict(size=12, color="#2878D0")
))

normal_second = second_df[
    second_df["팀명"] != "울산웨일즈"
]

ulsan = second_df[
    second_df["팀명"] == "울산웨일즈"
]

fig3.add_trace(go.Scatter(
    x=normal_second["ERA"],
    y=normal_second["승수"],
    mode="markers+text",
    name="2군",
    text=normal_second["표시명"],
    textposition="bottom center",
    marker=dict(size=12, color="#FF9933")
))

fig3.add_trace(go.Scatter(
    x=ulsan["ERA"],
    y=ulsan["승수"],
    mode="markers+text",
    name="울산웨일즈",
    text=["울산웨일즈2 ★"],
    textposition="top center",
    marker=dict(
        size=23,
        color="#39FF14",
        line=dict(color="#168000", width=2)
    )
))

fig3.update_layout(
    title="2026년 1군·2군 ERA와 승수 비교",
    xaxis_title="ERA",
    yaxis_title="승수",
    height=580
)

st.plotly_chart(fig3, use_container_width=True)

# ==========================================
# 9. 회귀분석 모델 및 평가
# ==========================================

st.divider()
st.header("5. 심화탐구: 선형회귀 분석")

st.write("""
상관관계 분석에서 더 나아가 선형회귀 모델을 만듭니다.

데이터를 학습용 80%, 테스트용 20%로 나누고
학습하지 않은 데이터로 모델의 성능을 확인합니다.
평가 지표는 R²와 MAE 두 가지만 사용합니다.
""")

st.subheader("회귀분석 모델 구성")

st.markdown("""
- 독립변수(X): 팀 평균자책점(ERA)
- 종속변수(Y): 팀 승수(W)
- 학습 데이터: 전체 데이터의 80%
- 테스트 데이터: 전체 데이터의 20%
- 회귀 방법: 단순 선형회귀
""")

def train_and_evaluate(data):

    X = data[["ERA"]]
    y = data["승수"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 학습용 데이터로 모델 학습
    evaluation_model = LinearRegression()
    evaluation_model.fit(X_train, y_train)

    # 테스트 데이터 예측
    predictions = evaluation_model.predict(X_test)

    # 평가 지표
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    # 전체 데이터로 최종 예측용 모델 생성
    final_model = LinearRegression()
    final_model.fit(X, y)

    return {
        "model": final_model,
        "r2": r2,
        "mae": mae,
        "test_size": len(X_test),
        "train_size": len(X_train),
        "actual": y_test,
        "predictions": predictions
    }


first_result = train_and_evaluate(first_df)
second_result = train_and_evaluate(second_df)

# ==========================================
# 10. 1군 모델 평가
# ==========================================

st.subheader("① 1군 회귀모델 평가")

col1, col2, col3 = st.columns(3)

col1.metric(
    "R² 결정계수",
    f"{first_result['r2']:.3f}"
)

col2.metric(
    "MAE 평균절대오차",
    f"{first_result['mae']:.2f}승"
)

col3.metric(
    "테스트 데이터",
    f"{first_result['test_size']}개"
)

st.write(
    f"학습 데이터 {first_result['train_size']}개 / "
    f"테스트 데이터 {first_result['test_size']}개"
)

# ==========================================
# 11. 2군 모델 평가
# ==========================================

st.subheader("② 2군 회귀모델 평가")

col1, col2, col3 = st.columns(3)

col1.metric(
    "R² 결정계수",
    f"{second_result['r2']:.3f}"
)

col2.metric(
    "MAE 평균절대오차",
    f"{second_result['mae']:.2f}승"
)

col3.metric(
    "테스트 데이터",
    f"{second_result['test_size']}개"
)

st.write(
    f"학습 데이터 {second_result['train_size']}개 / "
    f"테스트 데이터 {second_result['test_size']}개"
)

st.warning(
    "2군은 데이터가 12개로 적어 테스트 데이터도 3개뿐입니다. "
    "따라서 R²와 MAE가 일부 구단 기록에 크게 영향을 받을 수 있습니다."
)

# ==========================================
# 12. 회귀모델 예측 결과 시각화
# ==========================================

st.subheader("③ 실제 승수와 예측 승수 비교")

evaluation_choice = st.selectbox(
    "평가할 모델",
    ["1군", "2군"]
)

if evaluation_choice == "1군":
    result = first_result
else:
    result = second_result

prediction_df = pd.DataFrame({
    "실제 승수": result["actual"].values,
    "예측 승수": result["predictions"]
})

fig4 = px.scatter(
    prediction_df,
    x="실제 승수",
    y="예측 승수",
    title=f"{evaluation_choice} 실제 승수와 예측 승수 비교"
)

minimum = min(
    prediction_df["실제 승수"].min(),
    prediction_df["예측 승수"].min()
)

maximum = max(
    prediction_df["실제 승수"].max(),
    prediction_df["예측 승수"].max()
)

fig4.add_trace(go.Scatter(
    x=[minimum, maximum],
    y=[minimum, maximum],
    mode="lines",
    name="실제값과 예측값이 같은 선",
    line=dict(dash="dash")
))

fig4.update_layout(height=450)

st.plotly_chart(fig4, use_container_width=True)

# ==========================================
# 13. 직접 승수 예측하기
# ==========================================

st.divider()
st.header("6. ERA를 이용한 승수 예측 프로그램")

st.write(
    "팀의 평균자책점(ERA)을 입력하면 회귀모델이 "
    "예상 승수를 계산합니다."
)

model_choice = st.radio(
    "사용할 회귀모델 선택",
    ["1군 모델", "2군 모델"],
    horizontal=True
)

if model_choice == "1군 모델":
    selected_model = first_result["model"]
    data_min = first_df["ERA"].min()
    data_max = first_df["ERA"].max()
else:
    selected_model = second_result["model"]
    data_min = second_df["ERA"].min()
    data_max = second_df["ERA"].max()

era_input = st.number_input(
    "예상 ERA 입력",
    min_value=0.0,
    max_value=15.0,
    value=3.81,
    step=0.01,
    format="%.2f"
)

if st.button("예상 승수 계산하기", type="primary"):

    predicted_wins = selected_model.predict(
        pd.DataFrame({"ERA": [era_input]})
    )[0]

    st.subheader("예측 결과")

    st.metric(
        "예상 승수",
        f"{predicted_wins:.1f}승"
    )

    if data_min <= era_input <= data_max:
        st.success(
            "입력한 ERA는 모델이 학습한 데이터의 범위 안에 있습니다."
        )
    else:
        st.warning(
            "입력한 ERA가 학습 데이터 범위를 벗어났습니다. "
            "따라서 외삽에 해당하며 예측 결과의 신뢰도가 낮을 수 있습니다."
        )

# ==========================================
# 14. 울산웨일즈 특별 예측
# ==========================================

st.divider()
st.header("7. 특별 심화탐구: 울산웨일즈의 1군 생존 가능성")

st.write("""
퓨처스리그 ERA 1위 울산웨일즈의 ERA 3.81을
1군 회귀모델에 입력하여 예상 승수를 계산합니다.
""")

ulsan_era = 3.81

ulsan_prediction = first_result["model"].predict(
    pd.DataFrame({"ERA": [ulsan_era]})
)[0]

kbo_average = first_df[
    first_df["연도"] == 2026
]["ERA"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("울산웨일즈 ERA", "3.81")
col2.metric("2026년 1군 평균 ERA", f"{kbo_average:.2f}")
col3.metric("1군 모델 예상 승수", f"{ulsan_prediction:.1f}승")

if ulsan_era < first_df["ERA"].min():
    st.warning(
        "울산웨일즈의 ERA는 1군 학습 데이터의 최솟값보다 낮습니다. "
        "이번 승수 예측은 학습 범위 밖의 외삽이므로 "
        "참고용으로만 해석해야 합니다."
    )

st.subheader("울산웨일즈 분석 질문")

question = st.text_input(
    "탐구 질문",
    value="퓨처스리그 ERA 1위 울산웨일즈는 과연 1군에서도 생존할 수 있을까?"
)

st.write("**분석 결과를 해석할 때 생각해 볼 점**")

st.markdown("""
1. 울산웨일즈의 ERA는 1군 구단과 비교했을 때 어느 정도 수준인가?
2. 1군 회귀모델로 계산한 예상 승수는 어느 정도인가?
3. 실제 퓨처스리그 승수와 1군 모델의 예상 승수에는 어떤 차이가 있는가?
4. 1군과 2군의 경기 수준 차이가 예측 결과에 영향을 줄 수 있는가?
""")

# ==========================================
# 15. 분석의 한계
# ==========================================

st.divider()
st.header("8. 분석의 한계")

st.write("""
1. 1군과 퓨처스리그의 경기 수준과 상대 타자의 수준은 다르다.
2. 2군 데이터는 12개 구단뿐이므로 모델 평가 결과가 불안정할 수 있다.
3. ERA 하나만으로 승수를 정확하게 예측하기 어렵다.
4. 타격, 수비, 선수층 등 다른 요인은 모델에 반영되지 않았다.
5. 울산웨일즈의 1군 예상 승수는 실제 1군 성적이 아닌 가상 비교 결과다.
6. 울산웨일즈의 ERA는 1군 학습 데이터 범위 밖이므로 외삽의 한계가 있다.
""")

st.caption(
    "자료: 제공된 2024~2026년 KBO 구단 기록 및 "
    "2026년 퓨처스리그 구단 기록"
)

