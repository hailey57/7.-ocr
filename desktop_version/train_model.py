"""MNIST 손글씨 숫자 데이터로 인식 모델을 학습하고 model.joblib로 저장한다."""
import time

import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

print("MNIST 데이터셋 다운로드 중... (처음 실행 시 몇 분 걸릴 수 있습니다)")
mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X = mnist.data.astype(np.float32) / 255.0
y = mnist.target.astype(np.int32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000, random_state=42, stratify=y
)

print(f"학습 데이터: {X_train.shape[0]}개, 테스트 데이터: {X_test.shape[0]}개")
print("모델 학습 시작...")

start = time.time()
model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    max_iter=40,
    early_stopping=True,
    n_iter_no_change=5,
    random_state=42,
    verbose=True,
)
model.fit(X_train, y_train)
print(f"학습 완료 ({time.time() - start:.1f}초)")

accuracy = model.score(X_test, y_test)
print(f"테스트 정확도: {accuracy * 100:.2f}%")

joblib.dump(model, "model.joblib")
print("모델을 model.joblib 파일로 저장했습니다.")
