import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )
    print("Download complete!")


base_options = python.baseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
detector= vision.HandLandmarker.create_from_options(options)

cap= cv2.VideoCapture(0)
canvas= None
prev_x, prev_y = 0, 0
brush_size= 8

colors= [
    ("Green", (0, 255, 0)),
    ("Red", (0, 0, 255)),
    ("Blue", (255, 0, 0)),
    ("Yellow",(0, 255, 255)),
    ("White",(255, 255, 255)),
    ("Orange",(0, 165, 255)),
    ("Pink", (203, 192, 255)),
    ("Eraser", (0, 0, 0)),
]

draw_color= colors[0][1] 
selected_index = 0

PALETTE_START_X = 10   
PALETTE_Y = 10         
SWATCH_SIZE = 50        
SWATCH_GAP = 10         

hover_index = -1
hover_counter = 0
HOVER_THRESHOLD = 20    

def is_finger_up(landmarks, tip_id, pip_id):
    return landmarks[tip_id].y < landmarks[pip_id].y

def draw_palette(frame, selected_index, hover_index, hover_counter):
    for i, (name, color) in enumerate(colors):
        x=PALETTE_START_X+i*(SWATCH_SIZE+SWATCH_GAP)

        cv2.rectangle(frame, (x, PALETTE_Y), (x + SWATCH_SIZE, PALETTE_Y + SWATCH_SIZE), color, -1)
        cv2.rectangle(frame, (x, PALETTE_Y), (x + SWATCH_SIZE, PALETTE_Y + SWATCH_SIZE), (255, 255, 255), 1)

        if i==selected_index:
            cv2.rectangle(frame, (x - 4, PALETTE_Y - 4), (x + SWATCH_SIZE + 4, PALETTE_Y + SWATCH_SIZE + 4), (255, 255, 255), 3)

        if i==hover_index:
            progress = int(SWATCH_SIZE * hover_counter/HOVER_THRESHOLD)
            cv2.rectangle(frame,(x, PALETTE_Y+SWATCH_SIZE-6),(x+progress, PALETTE_Y + SWATCH_SIZE), (255, 255, 255), -1)

        if name== "Eraser":
            cv2.putText(frame, "E",(x+17,PALETTE_Y +32),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255, 255, 255), 2)

    return frame
def get_hovered_swatch(cx, cy):
    for i, _ in enumerate(colors):
        x = PALETTE_START_X + i * (SWATCH_SIZE + SWATCH_GAP)
        if x <= cx <= x + SWATCH_SIZE and PALETTE_Y <= cy <= PALETTE_Y + SWATCH_SIZE:
            return i
    return -1


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            for landmark in hand_landmarks:
                lx = int(landmark.x * w)
                ly = int(landmark.y * h)
                cv2.circle(frame, (lx, ly), 4, (255, 0, 255), -1)

            index_up = is_finger_up(hand_landmarks, 8, 6)
            middle_up = is_finger_up(hand_landmarks, 12, 10)

            index_tip = hand_landmarks[8]
            cx = int(index_tip.x * w)
            cy = int(index_tip.y * h)

            if index_up and not middle_up:
                
                hovered= get_hovered_swatch(cx, cy)
                if hovered != -1:
                    if hovered == hover_index:
                        hover_counter += 1
                    else:
                        hover_index = hovered
                        hover_counter = 0

                    if hover_counter >= HOVER_THRESHOLD:
                        selected_index = hovered
                        draw_color = colors[hovered][1]
                        hover_counter = 0

                    prev_x, prev_y = 0, 0 
                else:
                    hover_index = -1
                    hover_counter = 0
                    cv2.putText(frame,"DRAWING",(100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,(0, 255, 0), 2)
                    cv2.circle(frame,(cx, cy),10, draw_color, -1)
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = cx, cy

                    cv2.line(canvas, (prev_x, prev_y), (cx, cy), draw_color, brush_size)
                    prev_x, prev_y = cx, cy

            elif index_up and middle_up:
                hover_index = -1
                hover_counter = 0
                cv2.putText(frame, "PEN LIFTED", (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                prev_x, prev_y = 0, 0

            else:
                hover_index = -1
                hover_counter = 0
                prev_x, prev_y = 0, 0

    else:
        hover_index = -1
        hover_counter = 0
        prev_x, prev_y = 0, 0

    
    frame=draw_palette(frame, selected_index, hover_index, hover_counter)

    
    cv2.putText(frame, f"Color:{colors[selected_index][0]}",(10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[selected_index][1], 2)

    combined= cv2.addWeighted(frame, 0.7, canvas, 0.9, 0)
    cv2.imshow("Finger Drawing", combined)

    key=cv2.waitKey(1) & 0xFF
    if key ==ord('q'):
        break
    elif key== ord('c'):
        canvas= np.zeros((h, w, 3), dtype=np.uint8)

cap.release()
cv2.destroyAllWindows()
