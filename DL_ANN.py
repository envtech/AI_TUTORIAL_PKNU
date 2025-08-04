import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

print(f"TensorFlow 버전: {tf.__version__}")


# Matplotlib 한글 폰트 설정
# Windows: Malgun Gothic, macOS: AppleGothic, Colab/Linux: NanumGothic (설치 필요)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False # 마이너스 기호 깨짐 방지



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

# '날짜' 컬럼을 datetime 형식으로 변환
df['날짜'] = pd.to_datetime(df['날짜'], errors='coerce')

# 날짜 정보를 이용한 추가 피처 생성 (시간, 요일, 일, 월, 연도)
df['시간'] = df['날짜'].dt.hour
df['요일'] = df['날짜'].dt.dayofweek # 월=0, 일=6
df['일'] = df['날짜'].dt.day
df['월'] = df['날짜'].dt.month
df['연도'] = df['날짜'].dt.year

# 예측에 사용하지 않을 불필요 컬럼 제거 (원본 '날짜' 컬럼 포함)
df = df.drop(columns=['날짜', '시도', '측정소명', '측정소코드'])

# 대상 변수(PM10)와 독립 변수 설정
features = ['SO2', 'CO', 'O3', 'NO2', 'PM2.5', '시간', '요일', '일', '월', '연도']
target   = 'PM10'

# 모든 관련 컬럼을 숫자형으로 변환. (변환 오류 시 NaN 처리)
for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 예측에 필요한 컬럼(features 및 target) 중 NaN 값이 있는 행은 제거합니다.
df_processed = df.dropna(subset=features + [target])
print(f"\n누락값 처리 후 데이터 크기: {df_processed.shape[0]} 행")

if df_processed.empty:
    print("오류: 전처리 후 모델 학습에 사용할 데이터가 없습니다. CSV 파일의 데이터 형식을 확인하거나 결측치 처리 방식을 변경해보세요.")
    exit()



# =============================================================================
# 3. 데이터 분할 
# =============================================================================

# 독립 변수(X)와 종속 변수(y) 분리
X = df_processed[features]
y = df_processed[target]


# 학습 세트(Training Set)와 테스트 세트(Test Set)로 분할.
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)
print(f"\n학습 데이터 크기: {X_train.shape[0]} 행")
print(f"테스트 데이터 크기: {X_test.shape[0]} 행")


# =============================================================================
# 4. 특성 스케일링 (ANN 모델 학습의 핵심 단계)
# =============================================================================

# ANN 모델은 입력 데이터의 스케일에 매우 민감하므로,
# StandardScaler를 사용하여 데이터를 표준화.
# 평균을 0, 표준편차를 1로 조정합니다.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  
X_test_scaled  = scaler.transform(X_test)       

print("\n데이터 스케일링이 완료되었습니다.")


# =============================================================================
# 5. ANN 모델 구축 (Keras Sequential API 사용)
# =============================================================================

print("\nANN 모델 구축을 시작합니다...")
model = Sequential([
                     Dense(64, activation='relu',
                           input_shape=(X_train_scaled.shape[1],)),
                     Dense(32, activation='relu'),
                     Dense(1) # same as output dimension
                   ])

# 모델 컴파일:
# - optimizer: Adam 옵티마이저 (기본적으로 좋은 성능을 보이는 경사 하강법 알고리즘)
# - loss: Mean Squared Error (평균 제곱 오차), 회귀 문제에 가장 널리 사용되는 손실 함수
model.compile(optimizer='adam', loss='mean_squared_error')

# 모델 구조 요약 출력
print("\n[ANN 모델 요약]")
model.summary()


# =============================================================================
# 6. ANN 모델 학습
# =============================================================================

print("\nANN 모델 학습을 시작합니다...")
history = model.fit(
                     X_train_scaled, y_train,
                     epochs=100,         
                     batch_size=32,      
                     validation_split=0.2, 
                     verbose=1  # (0: 없음, 1: 진행 바, 2: 각 에포크 요약)
                    )
print("모델 학습이 완료되었습니다.")



# =============================================================================
# 7. 학습 과정 시각화 (선택 사항)
# =============================================================================

plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('ANN model train loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()


# =============================================================================
# 8. 모델 test 평가 
# =============================================================================

print("\n모델 성능 평가를 시작합니다...")

y_pred_scaled = model.predict(X_test_scaled)
# 예측 결과가 2D 배열 형태로 나오므로, 1D 배열로 변환
# (예: [[10.5], [20.1]] -> [10.5, 20.1])
y_pred = y_pred_scaled.flatten()

# 예측 정확도 검증 지표 계산 및 출력
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"평균 절대 오차 (MAE): {mae:.2f}")
print(f"결정계수 (R-squared): {r2:.2f}")
print(f"평균 제곱 오차 (MSE): {mse:.2f}")
print(f"평균 제곱근 오차 (RMSE): {rmse:.2f}")


# =============================================================================
# 9. 결과 시각화
# =============================================================================

plt.figure(figsize=(12, 6))

plt.scatter(y_test, y_pred, alpha=0.5) # 실제값 vs 예측값 산점도
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2) 

plt.xlabel("True PM10")
plt.ylabel("Predicted PM10")
plt.title("ANN model: PM10 conc.")

plt.grid(True)
plt.show()

# 예측값과 실제값 비교 (일부 샘플)
results = pd.DataFrame({'True': y_test.values, 'Predicted': y_pred})
print("\n[실제값과 예측값 비교 (일부 샘플)]")
print(results.head())

print("\nANN model done !!.")
