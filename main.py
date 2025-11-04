import cv2
import time
import pyautogui
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Scrolling speed is currently set to 300 pixels per scroll, you can adjust it as needed
SCROLL_SPEED = 300
SCROLL_DELAY = 1
CAM_WIDTH, CAM_HEIGHT = 640, 480

def detect_gesture(landmarks, handedness):
    fingers = []
    # Tips for index, middle, ring, pinky fingers
    tips = [mp_hands.HandLandmark.INDEX_FINGER_TIP, 
            mp_hands.HandLandmark.MIDDLE_FINGER_TIP, # Corrected: used mp_hands
            mp_hands.HandLandmark.RING_FINGER_TIP,   # Corrected: used mp_hands
            mp_hands.HandLandmark.PINKY_TIP]
    
    # Check if the four fingers are extended (tip above IP joint)
    for tip in tips:
        if landmarks.landmark[tip].y < landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0) # Store 0 if bent
       
    # Check for Thumb extension
    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_cmc = landmarks.landmark[mp_hands.HandLandmark.THUMB_CMC] # Base of the thumb (More stable than THUMB_IP)
    
    # Thumb is open if the tip is outside the approximate vertical line of the CMC joint
    if (handedness.classification[0].label == 'Right' and thumb_tip.x < thumb_cmc.x) or \
       (handedness.classification[0].label == 'Left' and thumb_tip.x > thumb_cmc.x):
        fingers.append(1)
    else:
        fingers.append(0)

    # All 5 fingers extended: Open Palm (Scroll Up)
    if sum(fingers) == 5:
        return "scroll up (Open Palm)"
    # All 5 fingers bent: Fist (Scroll Down)
    elif sum(fingers) == 0:
        return "scroll down (Fist)"
    # Any other combination
    else:
        return "none" 

cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)
last_scroll = p_time = 0

print("Gesture scroll control starting... \n Open Palm to scroll up, Fist to scroll down. \n Press q to exit.")

# Initialize the gesture variable before the loop (using singular for display)
current_gesture, handedness = "none", "Unknown"

while cap.isOpened():
    success, img = cap.read()
    if not success:
        print("Unknown error occurred while accessing the camera.")
        break

    img = cv2.flip(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 1)
    results = hands.process(img)
    
    current_gesture = "none"
    handedness = "Unknown" 

    if results.multi_hand_landmarks:
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # The gesture is assigned here
            current_gesture = detect_gesture(hand_landmarks, hand_handedness)
            handedness = hand_handedness.classification[0].label

            if (time.time() - last_scroll) > SCROLL_DELAY:
                if "scroll up" in current_gesture:
                    pyautogui.scroll(SCROLL_SPEED)
                    last_scroll = time.time()
                    cv2.putText(img, "Scrolling Up", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                elif "scroll down" in current_gesture:
                    pyautogui.scroll(-SCROLL_SPEED)
                    last_scroll = time.time()
                    cv2.putText(img, "Scrolling Down", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    fps = 1 / (time.time() - p_time) if time.time() - p_time > 0 else 0
    p_time = time.time()
    
    # Correct variable name: using 'current_gesture'
    cv2.putText(img, f"FPS: {int(fps)} | Hand: {handedness} | Gesture: {current_gesture}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Gesture Control", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()