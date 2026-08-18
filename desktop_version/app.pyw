"""손글씨 숫자 인식 프로그램 (그림판 형태 GUI).

마우스로 숫자를 그리고 '인식' 버튼을 누르면 학습된 모델이 숫자를 예측한다.
"""
import os
import sys
import tkinter as tk
from tkinter import messagebox

import joblib
import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

CANVAS_SIZE = 280
BRUSH_RADIUS = 10


class DigitRecognizerApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("손글씨 숫자 인식")
        self.root.resizable(False, False)

        self.last_x = None
        self.last_y = None

        # 실제 그림용 캔버스
        self.canvas = tk.Canvas(
            root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white", cursor="cross"
        )
        self.canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

        # 픽셀 추출용 내부 이미지 (캔버스와 동일하게 그림)
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<Button-1>", self.on_start)
        self.canvas.bind("<B1-Motion>", self.on_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.result_var = tk.StringVar(value="숫자를 그리고 [인식] 버튼을 누르세요")
        self.result_label = tk.Label(
            root, textvariable=self.result_var, font=("맑은 고딕", 16, "bold")
        )
        self.result_label.grid(row=1, column=0, columnspan=2, pady=(0, 10))

        self.predict_btn = tk.Button(
            root, text="인식", font=("맑은 고딕", 12), width=10, command=self.predict
        )
        self.predict_btn.grid(row=2, column=0, padx=10, pady=(0, 10))

        self.clear_btn = tk.Button(
            root, text="지우기", font=("맑은 고딕", 12), width=10, command=self.clear
        )
        self.clear_btn.grid(row=2, column=1, padx=10, pady=(0, 10))

    def on_start(self, event):
        self.last_x, self.last_y = event.x, event.y

    def on_move(self, event):
        x, y = event.x, event.y
        if self.last_x is not None:
            self.canvas.create_line(
                self.last_x,
                self.last_y,
                x,
                y,
                width=BRUSH_RADIUS * 2,
                fill="black",
                capstyle=tk.ROUND,
                smooth=True,
            )
            self.draw.line(
                [self.last_x, self.last_y, x, y],
                fill=0,
                width=BRUSH_RADIUS * 2,
                joint="curve",
            )
            r = BRUSH_RADIUS
            self.draw.ellipse([x - r, y - r, x + r, y + r], fill=0)
        self.last_x, self.last_y = x, y

    def on_release(self, event):
        self.last_x, self.last_y = None, None

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=255)
        self.result_var.set("숫자를 그리고 [인식] 버튼을 누르세요")

    def preprocess(self):
        # 흰 배경(255)에 검은 선(0) -> MNIST 형식(배경 0, 잉크 255)으로 반전
        arr = 255 - np.array(self.image, dtype=np.uint8)
        arr[arr < 30] = 0  # 잡음 제거

        ys, xs = np.nonzero(arr)
        if len(xs) == 0:
            return None

        # 잉크가 있는 영역만 잘라내기 (여백 포함)
        pad = 20
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, CANVAS_SIZE)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, CANVAS_SIZE)
        cropped = Image.fromarray(arr[y0:y1, x0:x1])

        # 긴 변을 20px로 맞춰 축소한 뒤 28x28 캔버스 중앙에 배치 (MNIST 전처리 방식)
        w, h = cropped.size
        if w > h:
            new_w = 20
            new_h = max(1, round(h * 20 / w))
        else:
            new_h = 20
            new_w = max(1, round(w * 20 / h))
        resized = cropped.resize((new_w, new_h), Image.LANCZOS)

        final = Image.new("L", (28, 28), color=0)
        left = (28 - new_w) // 2
        top = (28 - new_h) // 2
        final.paste(resized, (left, top))

        data = np.array(final, dtype=np.float32) / 255.0
        return data.reshape(1, -1)

    def predict(self):
        features = self.preprocess()
        if features is None:
            messagebox.showinfo("알림", "먼저 숫자를 그려주세요.")
            return

        probs = self.model.predict_proba(features)[0]
        digit = int(np.argmax(probs))
        confidence = probs[digit] * 100

        top3_idx = np.argsort(probs)[::-1][:3]
        top3_text = "  ".join(f"{i}:{probs[i] * 100:.1f}%" for i in top3_idx)

        self.result_var.set(f"예측 결과: {digit}  (확신도 {confidence:.1f}%)\n{top3_text}")


def main():
    if not os.path.exists(MODEL_PATH):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "모델 없음",
            "model.joblib 파일을 찾을 수 없습니다.\n"
            "먼저 train_model.py를 실행하여 모델을 학습시켜 주세요.",
        )
        sys.exit(1)

    model = joblib.load(MODEL_PATH)

    root = tk.Tk()
    DigitRecognizerApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
