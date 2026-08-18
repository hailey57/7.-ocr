// desktop_version/app.pyw의 DigitRecognizerApp.preprocess()와 동일한 전처리를 재현한다:
// 반전(잉크=흰색) -> 잡음 제거 -> 잉크 영역 crop(+padding) -> 긴 변 20px로 축소 -> 28x28 중앙 배치 -> 정규화

const CANVAS_SIZE = 280;
const BRUSH_WIDTH = 20; // desktop_version의 BRUSH_RADIUS(10)*2 와 동일

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const resultEl = document.getElementById("result");
const statusEl = document.getElementById("status");
const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");

let drawing = false;
let lastX = 0;
let lastY = 0;
let session = null;

function clearCanvas() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  resultEl.textContent = "숫자를 그리고 [인식] 버튼을 누르세요";
}

function getPos(evt) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const point = evt.touches ? evt.touches[0] : evt;
  return {
    x: (point.clientX - rect.left) * scaleX,
    y: (point.clientY - rect.top) * scaleY,
  };
}

function strokeLine(x0, y0, x1, y1) {
  ctx.strokeStyle = "#000";
  ctx.lineWidth = BRUSH_WIDTH;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
}

function startDraw(evt) {
  evt.preventDefault();
  drawing = true;
  const { x, y } = getPos(evt);
  lastX = x;
  lastY = y;
  strokeLine(x, y, x, y); // 점 하나만 찍어도 표시되도록
}

function moveDraw(evt) {
  if (!drawing) return;
  evt.preventDefault();
  const { x, y } = getPos(evt);
  strokeLine(lastX, lastY, x, y);
  lastX = x;
  lastY = y;
}

function endDraw() {
  drawing = false;
}

canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", moveDraw);
window.addEventListener("mouseup", endDraw);
canvas.addEventListener("touchstart", startDraw);
canvas.addEventListener("touchmove", moveDraw);
window.addEventListener("touchend", endDraw);

clearBtn.addEventListener("click", clearCanvas);

// --- 전처리 ---

function preprocess() {
  const { data } = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  const ink = new Uint8ClampedArray(CANVAS_SIZE * CANVAS_SIZE);

  let minX = CANVAS_SIZE, minY = CANVAS_SIZE, maxX = -1, maxY = -1;
  for (let y = 0; y < CANVAS_SIZE; y++) {
    for (let x = 0; x < CANVAS_SIZE; x++) {
      const i = y * CANVAS_SIZE + x;
      let v = 255 - data[i * 4]; // R 채널 기준 반전 (흑백 스트로크이므로 R=G=B)
      if (v < 30) v = 0;
      ink[i] = v;
      if (v > 0) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < 0) return null; // 그린 내용 없음

  const pad = 20;
  const x0 = Math.max(minX - pad, 0);
  const y0 = Math.max(minY - pad, 0);
  const x1 = Math.min(maxX + pad, CANVAS_SIZE - 1);
  const y1 = Math.min(maxY + pad, CANVAS_SIZE - 1);
  const cropW = x1 - x0 + 1;
  const cropH = y1 - y0 + 1;

  // crop 영역을 grayscale ImageData로 만들어 임시 캔버스에 그린다
  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = cropW;
  cropCanvas.height = cropH;
  const cropCtx = cropCanvas.getContext("2d");
  const cropImageData = cropCtx.createImageData(cropW, cropH);
  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      const srcI = (y0 + y) * CANVAS_SIZE + (x0 + x);
      const v = ink[srcI];
      const dstI = (y * cropW + x) * 4;
      cropImageData.data[dstI] = v;
      cropImageData.data[dstI + 1] = v;
      cropImageData.data[dstI + 2] = v;
      cropImageData.data[dstI + 3] = 255;
    }
  }
  cropCtx.putImageData(cropImageData, 0, 0);

  // 긴 변을 20px로 축소 (비율 유지)
  let newW, newH;
  if (cropW > cropH) {
    newW = 20;
    newH = Math.max(1, Math.round((cropH * 20) / cropW));
  } else {
    newH = 20;
    newW = Math.max(1, Math.round((cropW * 20) / cropH));
  }
  const resizeCanvas = document.createElement("canvas");
  resizeCanvas.width = newW;
  resizeCanvas.height = newH;
  const resizeCtx = resizeCanvas.getContext("2d");
  resizeCtx.imageSmoothingEnabled = true;
  resizeCtx.imageSmoothingQuality = "high";
  resizeCtx.drawImage(cropCanvas, 0, 0, cropW, cropH, 0, 0, newW, newH);

  // 28x28 검은 배경 캔버스 중앙에 배치
  const finalCanvas = document.createElement("canvas");
  finalCanvas.width = 28;
  finalCanvas.height = 28;
  const finalCtx = finalCanvas.getContext("2d");
  finalCtx.fillStyle = "#000";
  finalCtx.fillRect(0, 0, 28, 28);
  const left = Math.floor((28 - newW) / 2);
  const top = Math.floor((28 - newH) / 2);
  finalCtx.drawImage(resizeCanvas, left, top);

  const finalData = finalCtx.getImageData(0, 0, 28, 28).data;
  const features = new Float32Array(28 * 28);
  for (let i = 0; i < 28 * 28; i++) {
    features[i] = finalData[i * 4] / 255.0;
  }
  return features;
}

// --- 모델 로드 및 추론 ---

function softmaxIfNeeded(arr) {
  // skl2onnx zipmap=False 출력은 이미 확률이지만, 합이 1인지 확인 후 아니면 softmax 적용
  const sum = arr.reduce((a, b) => a + b, 0);
  if (Math.abs(sum - 1) < 1e-3) return arr;
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - max));
  const expSum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / expSum);
}

async function loadModel() {
  try {
    session = await ort.InferenceSession.create("model.onnx", {
      executionProviders: ["wasm"],
    });
    statusEl.textContent = "모델 준비 완료";
    predictBtn.disabled = false;
  } catch (err) {
    statusEl.textContent = "모델 로딩 실패: " + err.message;
    console.error(err);
  }
}

async function predict() {
  if (!session) return;
  const features = preprocess();
  if (!features) {
    resultEl.textContent = "먼저 숫자를 그려주세요.";
    return;
  }

  const tensor = new ort.Tensor("float32", features, [1, 784]);
  const inputName = session.inputNames[0];
  const outputs = await session.run({ [inputName]: tensor });

  const outputNames = session.outputNames;
  const probaOutput = outputs[outputNames[1]] || outputs[outputNames[0]];
  let probs = Array.from(probaOutput.data);
  probs = softmaxIfNeeded(probs);

  let digit = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[digit]) digit = i;
  }
  const confidence = (probs[digit] * 100).toFixed(1);

  const top3 = probs
    .map((p, i) => [i, p])
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([i, p]) => `${i}:${(p * 100).toFixed(1)}%`)
    .join("  ");

  resultEl.textContent = `예측 결과: ${digit}  (확신도 ${confidence}%)\n${top3}`;
}

predictBtn.addEventListener("click", predict);
predictBtn.disabled = true;

clearCanvas();
loadModel();
