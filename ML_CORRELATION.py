import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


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


# =============================================================================
# 2. 데이터 전처리(수치매핑, 정규화, 표준화, 결측치, 이상치)
# =============================================================================

# 측정소 선택
junggu_df = df[df['측정소명'] == '중구'].copy()

# 결과 확인
print(junggu_df.head())


# 수치매핑: 'PM10' 값이 100보다 크면 1, 아니면 0인 새 칼럼 생성
junggu_df['PM10_flag'] = (junggu_df['PM10'] > 100).astype(int)

# 결과 확인
print(junggu_df[['PM10', 'PM10_flag']].head())



# Min-Max 정규화: (x - min) / (max - min)
pm10_min = junggu_df['PM10'].min()
pm10_max = junggu_df['PM10'].max()

junggu_df['PM10_norm'] = (junggu_df['PM10'] - pm10_min) / (pm10_max - pm10_min)

# 결과 확인
print('')
print(junggu_df[['PM10', 'PM10_norm']].head())



# 표준화
# Z-score 정규화: (x - 평균) / 표준편차
pm10_mean = junggu_df['PM10'].mean()
pm10_std  = junggu_df['PM10'].std()

junggu_df['PM10_zscore'] = (junggu_df['PM10'] - pm10_mean) / pm10_std

# 결과 확인
print('')
print(junggu_df[['PM10', 'PM10_zscore']].head())



# 결측치 처리

# 결측치 개수 확인
missing_count = junggu_df['PM10'].isna().sum()
print(f"\n'PM10' 열의 결측치 개수: {missing_count}")

# 결측치 제거
#junggu_df = junggu_df.dropna(subset=['PM10'])
junggu_df = junggu_df.dropna()


# 이상치 처리
# 전체 샘플 수
total_samples = len(junggu_df)

# 이상치 조건 정의
outlier_condition = (junggu_df['PM10'] <= 0) | (junggu_df['PM10'] > 900)

# 이상치 개수 확인
outlier_count = outlier_condition.sum()

# 출력
print(f"이상치 처리 전 샘플 수: {total_samples}")
print(f"이상치 개수: {outlier_count}")

# 이상치 제거
junggu_df = junggu_df[~outlier_condition]


# =============================================================================
# 3. 데이터 분리
# =============================================================================

# Feature와 Label 분리
X = junggu_df[['PM2.5', 'SO2', 'NO2', 'CO', 'O3']]
y = junggu_df['PM10']

# 확인
print("Feature 샘플:")
print(X.head())

print("\nLabel 샘플:")
print(y.head())


# 학습/테스트 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
                                    X, y, test_size=0.2,
                                    random_state=42
                                  )

# 분할 확인
print("훈련 데이터 개수:", len(X_train))
print("테스트 데이터 개수:", len(X_test))


# =============================================================================
# 4. 선형회귀 학습
# =============================================================================

train_X = X_train['PM2.5'].reset_index(drop=True).to_frame()  # 2차원으로
train_y = y_train.reset_index(drop=True)

# 모델 초기화.
lrmodel = LinearRegression()

# train_X, train_Y 데이터를 학습.
lrmodel.fit(train_X, train_y)

# 예측값 계산
y_train_pred = lrmodel.predict(train_X)



# 학습한 결과를 시각화.
plt.scatter(train_X, train_y) 

plt.plot(train_X, y_train_pred, color='red',
         label='Regression Line') 


#plt.xlim(0, 10) 
#plt.ylim(0, 10) 
plt.title('Training Result')

plt.show() 



# =============================================================================
# 5. 선형회귀 검증
# =============================================================================

test_X = X_test['PM2.5'].reset_index(drop=True).to_frame()  # 2차원으로
test_y = y_test.reset_index(drop=True)


# 예측값 계산
y_test_pred = lrmodel.predict(test_X)


# 학습한 결과를 시각화.
plt.scatter(test_X, test_y) 

plt.plot(test_X, y_test_pred, color='red',
         label='Regression Line') 

#plt.xlim(0, 10) 
#plt.ylim(0, 10) 
plt.title('Test Result')

plt.show() 



# =============================================================================
#  6. 다중회귀 학습
# =============================================================================
train_X = X_train.reset_index(drop=True)  
train_y = y_train.reset_index(drop=True)


# 다중 선형 회귀 모델을 초기화 하고 학습
lrmodel = LinearRegression()
lrmodel.fit(train_X, train_y)


#학습된 파라미터 값
beta_0 = lrmodel.intercept_ # y절편 (기본 판매량)
beta_1 = lrmodel.coef_[0] # 1번째 변수에 대한 계수 (페이스북)
beta_2 = lrmodel.coef_[1] # 2번째 변수에 대한 계수 (TV)
beta_3 = lrmodel.coef_[2] # 3번째 변수에 대한 계수 (신문)

print("beta_0: %f" % beta_0)
print("beta_1: %f" % beta_1)
print("beta_2: %f" % beta_2)
print("beta_3: %f" % beta_3)


#test_X에 대해서 예측.
pred_y = lrmodel.predict(train_X)


# 학습한 결과를 시각화.
plt.scatter(train_y, pred_y, color='blue',
            label='Regression Line') 

# 1:1 선 추가 (기준선)
min_val = min(train_y.min(), pred_y.min())
max_val = max(train_y.max(), pred_y.max())
plt.plot([min_val, max_val], [min_val, max_val],
         color='red', linestyle='--',
         label='1:1 Line')

#plt.xlim(0, 10) 
#plt.ylim(0, 10) 
plt.title('MLR Training Result')

plt.show() 



# =============================================================================
# 7. 다중선형회귀 검증
# =============================================================================

test_X = X_test.reset_index(drop=True)
test_y = y_test.reset_index(drop=True)


# 예측값 계산
y_test_pred = lrmodel.predict(test_X)


# 학습한 결과를 시각화.
plt.scatter(test_y, y_test_pred, color='red',
            label='Regression Line') # 회귀선

# 1:1 선 추가 (기준선)
min_val = min(train_y.min(), pred_y.min())
max_val = max(train_y.max(), pred_y.max())
plt.plot([min_val, max_val], [min_val, max_val],
         color='red', linestyle='--',
         label='1:1 Line')


#plt.xlim(0, 10) 
#plt.ylim(0, 10) 
plt.title('Test Result')

plt.show() 



# =============================================================================
# 8. 검증지수 
# =============================================================================
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# train 오차

# MSE (Mean Squared Error)
mse = mean_squared_error(train_y, y_train_pred)

# RMSE (Root Mean Squared Error)
rmse = np.sqrt(mse)

# MAE (Mean Absolute Error)
mae = mean_absolute_error(train_y, y_train_pred)

# R² (Coefficient of Determination)
r2 = r2_score(train_y, y_train_pred)

# MAPE (Mean Absolute Percentage Error)
# 0 division 방지를 위해 아주 작은 값으로 나누기 보정 가능
epsilon = 1e-10
mape = np.mean(np.abs((train_y - y_train_pred) / (train_y + epsilon))) * 100

# 결과 출력
print('------------------------')
print(f'MSE train : {mse:.4f}')
print(f'RMSE train: {rmse:.4f}')
print(f'MAE train : {mae:.4f}')
print(f'R^2 train : {r2:.4f}')
print(f'MAPE train: {mape:.2f}%')
print('------------------------')


# test 오차

# MSE (Mean Squared Error)
mse = mean_squared_error(test_y, y_test_pred)

# RMSE (Root Mean Squared Error)
rmse = np.sqrt(mse)

# MAE (Mean Absolute Error)
mae = mean_absolute_error(test_y, y_test_pred)

# R² (Coefficient of Determination)
r2 = r2_score(test_y, y_test_pred)

# MAPE (Mean Absolute Percentage Error)
# 0 division 방지를 위해 아주 작은 값으로 나누기 보정 가능
epsilon = 1e-10
mape = np.mean(np.abs((test_y - y_test_pred) / (test_y + epsilon))) * 100

# 결과 출력
print('------------------------')
print(f'MSE test : {mse:.4f}')
print(f'RMSE test: {rmse:.4f}')
print(f'MAE test : {mae:.4f}')
print(f'R^2 test : {r2:.4f}')
print(f'MAPE test: {mape:.2f}%')
print('------------------------')



