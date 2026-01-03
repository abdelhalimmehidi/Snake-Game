import math
import random
import cv2
import numpy as np
import cvzone
from cvzone.HandTrackingModule import HandDetector

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

detector = HandDetector(detectionCon=0.7, maxHands=1)

class SnakeGame:
    def __init__(self, pathFood):
        self.points = []
        self.length = []
        self.currentLength = 0
        self.allowLength = 150
        self.previousHead = 0, 0

        self.imageFood = cv2.imread(pathFood, cv2.IMREAD_UNCHANGED)
        if self.imageFood is None:
            raise Exception(f"الصورة {pathFood} غير موجودة!")

        # إذا الصورة ليس بها ألفا، أضف قناة شفافية
        if self.imageFood.shape[2] == 3:
            b, g, r = cv2.split(self.imageFood)
            alpha = 255 * np.ones(b.shape, dtype=b.dtype)
            self.imageFood = cv2.merge([b, g, r, alpha])

        # تصغير الصورة
        self.imageFood = cv2.resize(self.imageFood, (50, 50))
        self.hFood, self.wFood, _ = self.imageFood.shape

        self.foodpoints = 0, 0
        self.randomFoodLocation()
        self.score = 0

    def randomFoodLocation(self):
        self.foodpoints = random.randint(100, 600), random.randint(100, 400)

    def update(self, imgMain, currentHead):
        px, py = self.previousHead
        cx, cy = currentHead
        self.points.append([cx, cy])

        distance = math.hypot(cx - px, cy - py)
        self.length.append(distance)
        self.currentLength += distance
        self.previousHead = cx, cy

        while self.currentLength > self.allowLength:
            self.currentLength -= self.length[0]
            self.length.pop(0)
            self.points.pop(0)

        if self.points:
            for i, point in enumerate(self.points):
                if i != 0:
                    cv2.line(imgMain, tuple(self.points[i - 1]), tuple(self.points[i]), (0, 0, 255), 3)
            cv2.circle(imgMain, tuple(self.points[-1]), 20, (200, 0, 200), cv2.FILLED)

        rx, ry = self.foodpoints
        imgMain = cvzone.overlayPNG(imgMain, self.imageFood,
                                    pos=(rx - self.wFood // 2, ry - self.hFood // 2))

        headX, headY = currentHead
        if rx - 30 < headX < rx + 30 and ry - 30 < headY < ry + 30:
            self.randomFoodLocation()
            self.allowLength += 50
            self.score += 1

        cv2.putText(imgMain, f'Score: {self.score}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 0, 0), 2)

        return imgMain

game = SnakeGame('halim.jpg')

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    hands, img = detector.findHands(img)
    if hands:
        lmList = hands[0]['lmList']
        pointIndex = lmList[8][0:2]
        img = game.update(img, pointIndex)

    cv2.imshow("SnakeGame", img)
    key = cv2.waitKey(1)
