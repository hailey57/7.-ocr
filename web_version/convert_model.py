"""desktop_version/model.joblib(scikit-learn MLPClassifier)을 브라우저에서 실행 가능한
ONNX 형식(model.onnx)으로 변환한다. 재학습 없이 기존 모델 가중치를 그대로 재사용한다."""
import os

import joblib
import numpy as np
from skl2onnx import to_onnx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_MODEL = os.path.join(BASE_DIR, "..", "desktop_version", "model.joblib")
DST_MODEL = os.path.join(BASE_DIR, "model.onnx")

print(f"Loading {SRC_MODEL} ...")
model = joblib.load(SRC_MODEL)

sample = np.zeros((1, 784), dtype=np.float32)
onnx_model = to_onnx(
    model,
    sample,
    target_opset=17,
    options={id(model): {"zipmap": False}},
)

with open(DST_MODEL, "wb") as f:
    f.write(onnx_model.SerializeToString())
print(f"Saved {DST_MODEL}")

# --- 변환 검증: 원본(sklearn) vs 변환본(onnxruntime) 예측 비교 ---
import onnxruntime as ort

rng = np.random.default_rng(0)
X_test = rng.random((20, 784), dtype=np.float32)

sk_pred = model.predict(X_test)
sk_proba = model.predict_proba(X_test)

sess = ort.InferenceSession(DST_MODEL, providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
output_names = [o.name for o in sess.get_outputs()]
onnx_out = sess.run(output_names, {input_name: X_test})
onnx_label, onnx_proba = onnx_out[0], onnx_out[1]

label_match = np.array_equal(sk_pred, onnx_label)
proba_close = np.allclose(sk_proba, onnx_proba, atol=1e-4)
print(f"label match: {label_match}, proba close: {proba_close}")
if not (label_match and proba_close):
    raise SystemExit("ONNX conversion verification FAILED")
print("ONNX conversion verified OK")
