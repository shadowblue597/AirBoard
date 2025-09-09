import cv2
import math

import mediapipe as mp
import numpy as np

def dot(v1, v2):
    if len(v1) == len(v2):
        result = 0
        for c1, c2 in zip(v1, v2):
            result += c1 * c2
    
        return result
    else:
        print("Dimensions of two vectors are not same.")

def norm(v):
    return dot(v, v) ** (1 / 2)

def vec2ang(v1, v2):
    try:
        angle = math.degrees(math.acos(dot(v1, v2) / (norm(v1) * norm(v2))))
    except:
        angle = 180

    return angle

def hand_angle(hand):
    angle_list = list()

    for idx in range(5):
        start_x = int(hand[0][0]) - int(hand[4 * idx + 2][0])
        start_y = int(hand[0][1]) - int(hand[4 * idx + 2][1])
        start = (start_x, start_y)
        end_x = int(hand[4 * idx + 3][0]) - int(hand[4 * idx + 4][0])
        end_y = int(hand[4 * idx + 3][1]) - int(hand[4 * idx + 4][1])
        end = (end_x, end_y)
        angle = vec2ang(start, end)
        angle_list.append(angle)
    # print(angle_list)
    return angle_list

def hand_pos(finger_angle):
    flag = True
    for idx in range(len(finger_angle)):
        check = finger_angle[idx] < 50 if idx == 1 else finger_angle[idx] >= 20
        flag = flag and check
    
    if flag:
        return '1'
    else:
        return ''
    
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
LINE_TYPE = cv2.LINE_AA
THICKNESS = 5

with mp_hands.Hands(
    model_complexity = 0,
    min_detection_confidence = 0.5,
    min_tracking_confidence = 0.5
) as hands:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera!")
        exit()

    flag = True
    dots = list()
    color = (0, 0, 255, 255)
    w, h = 540, 310
    board = np.zeros((h, w, 4), dtype='uint8') 

    while flag:
        ret, frame = cap.read()
        frame = cv2.resize(frame, (w, h))
        frame = cv2.flip(frame, 1)

        if not ret:
            print("Cannot receive frame!")
            break

        detect_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        drawing_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
        results = hands.process(detect_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                finger_points = list()
                for coord in hand_landmarks.landmark:
                    x = coord.x * w
                    y = coord.y * h
                    finger_points.append((x, y))
            
                if finger_points:
                    finger_angle = hand_angle(finger_points)
                    text = hand_pos(finger_angle)
                    if text == '1':
                        fx = int(finger_points[8][0])
                        fy = int(finger_points[8][1])

                        dots.append([fx, fy])
                        dl = len(dots)
                        if dl > 1:
                            dx1 = dots[dl - 2][0]
                            dy1 = dots[dl - 2][1]
                            dx2 = dots[dl - 1][0]
                            dy2 = dots[dl - 1][1]
                            cv2.line(board, (dx1, dy1), (dx2, dy2), color, THICKNESS)
                    else:
                        dots = list()
        
        for j in range(w):
            for k in range(3):
                drawing_frame[:, j, k] = drawing_frame[:, j, k] * (1 - board[:, j, 3] / 255) + board[:, j, k] * (board[:, j, 3] / 255)
                # drawing_frame[:, j, k] = drawing_frame[:, j, k] 
        
        cv2.imshow("test", drawing_frame)

        key = cv2.waitKey(5)
        if key == ord('q'):
            flag = False
        if key == ord('r'):
            board = np.zeros((h, w, 4), dtype='uint8')

cap.release()
cv2.destroyAllWindows()