import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import mean_squared_error


plt.rcParams['font.family'] = 'Malgun Gothic' # Windows 사용자용
plt.rcParams['axes.unicode_minus'] = False

print("데이터 로드 및 PM2.5 예측을 위한 랜덤포레스트 모델링을 시작합니다.")


# =============================================================================
# 1.엑셀 파일 읽기 
# =============================================================================
 
file = 'seoul_202403.xls'  
df = pd.read_excel(file)

# 칼럼명 변경
df = df.rename(columns={
                    '아황산가스': 'SO2',
                    '이산화질소': 'NO2',
                    '일산화탄소': 'CO',
                    '오존': 'O3'  
                })


# 데이터 확인
print(df.head())
df.info()


# =============================================================================
# 2. 데이터 전처리
# =============================================================================

# '날짜' 컬럼을 datetime 형식으로 변환합니다.
# 오류가 있는 행은 NaT로 변환될 수 있으므로, 이후 제거할 수 있도록 errors='coerce'를 사용합니다.
df['날짜'] = pd.to_datetime(df['날짜'], errors='coerce')

# 날짜 정보를 이용한 추가 피처 생성 (시간, 요일, 일, 월, 연도)
df['시간'] = df['날짜'].dt.hour
df['요일'] = df['날짜'].dt.dayofweek # 월=0, 일=6
df['일']   = df['날짜'].dt.day
df['월']   = df['날짜'].dt.month
df['연도'] = df['날짜'].dt.year

# 불필요하거나 예측에 사용하지 않을 컬럼 제거
# '시도', '측정소명', '측정소코드'는 고정값이거나 범주형이므로 여기서는 제외하고,
# '날짜' 원본 컬럼도 사용하지 않습니다.
df = df.drop(columns=['날짜', '시도', '측정소명', '측정소코드'])

# 대상 변수와 독립 변수 설정
# PM2.5를 예측하기 위한 특성들입니다.
features = ['SO2', 'CO', 'O3', 'NO2', 'PM10', '시간', '요일', '일', '월', '연도']
target   = 'PM2.5'

# 수치형 컬럼의 누락값 처리 (NaN 또는 빈 문자열을 NaN으로 변환 후 제거)
# 일부 컬럼에 데이터가 누락되어 비어있는 경우가 발생합니다.
# 여기서는 NaN이 포함된 모든 행을 제거합니다. (단순화된 접근)
# 실제 프로젝트에서는 평균값, 중앙값 등으로 결측치를 채우는 방법을 고려할 수 있습니다.
df_processed = df[features + [target]].dropna()
print(f"\n누락값 처리 후 데이터 크기: {df_processed.shape[0]} 행")

# PM2.5와 특성들의 데이터 타입을 수치형으로 변환 (간혹 object 타입으로 로드될 수 있음)
# errors='coerce'를 사용하여 숫자로 변환할 수 없는 값은 NaN으로 만듭니다.
# 이후 NaN은 dropna()로 제거됩니다.
for col in features + [target]:
    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
df_processed.dropna(subset=features + [target], inplace=True) # 다시 한번 NaN 제거

if df_processed.empty:
    print("오류: 전처리 후 모델 학습에 사용할 데이터가 없습니다. CSV 파일의 데이터 형식을 확인하거나 결측치 처리 방식을 변경해보세요.")
    exit()


# =============================================================================
# 3. 데이터 분할
# =============================================================================

X = df_processed[features]
y = df_processed[target]

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)
print(f"\n학습 데이터 크기: {X_train.shape[0]} 행")
print(f"테스트 데이터 크기: {X_test.shape[0]} 행")


# =============================================================================
# 4. 랜덤포레스트 모델 학습
# =============================================================================

# n_estimators: 사용할 결정 트리의 개수
# random_state: 결과의 재현성을 위한 시드값
print("\n랜덤포레스트 모델 학습을 시작합니다...")
model = RandomForestRegressor(n_estimators=100,
                              random_state=42,
                              n_jobs=-1) # n_jobs=-1로 병렬 처리
model.fit(X_train, y_train)
print("모델 학습이 완료되었습니다.")


# =============================================================================
# 5. 모델 평가
# =============================================================================

print("\n모델 성능 평가를 시작합니다...")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"평균 절대 오차 (MAE): {mae:.2f}")
print(f"결정계수 (R-squared): {r2:.2f}")

# 특성 중요도 확인 (어떤 특성이 PM2.5 예측에 가장 중요한 영향을 미 미쳤는지)
feature_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\n[특성 중요도]")
print(feature_importances)


# =============================================================================
# 6. 결과 시각화 (선택 사항)
# =============================================================================

plt.figure(figsize=(12, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2) # 완벽 예측 선
plt.xlabel("실제 PM2.5 농도")
plt.ylabel("예측 PM2.5 농도")
plt.title("랜덤포레스트 모델: 실제 vs 예측 PM2.5 농도")
plt.grid(True)
plt.show()

# 예측값과 실제값 비교 (일부 샘플)
results = pd.DataFrame({'실제값': y_test, '예측값': y_pred})
print("\n[실제값과 예측값 비교 (일부 샘플)]")
print(results.head())


# =============================================================================
# 7. 모델 평가
# =============================================================================

print("\n모델 성능 평가를 시작합니다...")
y_pred = model.predict(X_test)

# 기존 지표
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# 추가될 지표
mse = mean_squared_error(y_test, y_pred) # 평균 제곱 오차
rmse = np.sqrt(mse) # 평균 제곱근 오차 (RMSE = sqrt(MSE))

print(f"평균 절대 오차 (MAE): {mae:.2f}")
print(f"결정계수 (R-squared): {r2:.2f}")
print(f"평균 제곱 오차 (MSE): {mse:.2f}") # 추가된 부분
print(f"평균 제곱근 오차 (RMSE): {rmse:.2f}") # 추가된 부분

# 특성 중요도 확인 (어떤 특성이 PM2.5 예측에 가장 중요한 영향을 미 미쳤는지)
# (이 부분은 이전과 동일)
feature_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\n[특성 중요도]")
print(feature_importances)


print("\ndone!!.")