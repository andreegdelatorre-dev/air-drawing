import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
cap = cv2.VideoCapture(0)
canvas = np.zeros((480, 640, 3), np.uint8)
prev_point = None
color = (0, 0, 255)
puno_anterior = False

def puno_cerrado(lm):
    dedos = [8, 12, 16, 20]
    bases = [6, 10, 14, 18]
    for d, b in zip(dedos, bases):
        if lm[d].y < lm[b].y:
            return False
    return True

def solo_indice(lm):
    indice_arriba = lm[8].y < lm[6].y
    medio_abajo = lm[12].y > lm[10].y
    anular_abajo = lm[16].y > lm[14].y
    menique_abajo = lm[20].y > lm[18].y
    return indice_arriba and medio_abajo and anular_abajo and menique_abajo

def solo_menique(lm):
    menique_arriba = lm[20].y < lm[18].y
    indice_abajo = lm[8].y > lm[5].y
    medio_abajo = lm[12].y > lm[9].y
    return menique_arriba and indice_abajo and medio_abajo

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
        lm = result.multi_hand_landmarks[0].landmark
        h, w, _ = frame.shape
        cx, cy = int(lm[8].x * w), int(lm[8].y * h)

        if solo_menique(lm):
            canvas = np.zeros((480, 640, 3), np.uint8)
            prev_point = None
        else:
            puno_actual = puno_cerrado(lm)
            if puno_actual and not puno_anterior:
                if color == (0, 0, 255):
                    color = (255, 0, 0)
                else:
                    color = (0, 0, 255)
            puno_anterior = puno_actual

            if solo_indice(lm):
                if prev_point:
                    cv2.line(canvas, prev_point, (cx, cy), color, 5)
                prev_point = (cx, cy)
            else:
                prev_point = None
    else:
        prev_point = None
        puno_anterior = False

    mask = canvas.astype(bool).any(axis=2)
    combined = frame.copy()
    combined[mask] = canvas[mask]
    cv2.imshow("Air Drawing", combined)
    cv2.setWindowProperty("Air Drawing", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()