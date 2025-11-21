import cv2
import mediapipe as mp
import pyautogui
import math
import time
import numpy as np  

# --- CONFIGURATION ---
# Adjust these thresholds based on your distance from camera
CLICK_THRESHOLD = 40      # Pixels distance to trigger a click pinch
FIST_THRESHOLD = 50       # Pixels distance for "all fingers pinched" (scrolling)
SCROLL_SPEED = 30         # How fast to scroll
CLICK_COOLDOWN = 0.3      # Seconds between clicks to prevent spamming

# --- SETUP ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils
screen_w, screen_h = pyautogui.size()

# Variables for state tracking
last_click_time = 0
scroll_mode_active = False

# Helper function to calculate distance between two landmarks (in pixels)
def get_distance(p1, p2, frame_w, frame_h):
    x1, y1 = int(p1.x * frame_w), int(p1.y * frame_h)
    x2, y2 = int(p2.x * frame_w), int(p2.y * frame_h)
    return math.hypot(x2 - x1, y2 - y1), (x1, y1), (x2, y2)

# Start Webcam
cap = cv2.VideoCapture(0)
# Lower resolution for better performance, if needed
# cap.set(3, 640)
# cap.set(4, 480)

print("Mouse started. Press 'q' in the camera window to exit.")

while True:
    success, frame = cap.read()
    if not success: break
    
    # Flip horizontally for mirror view & get dimensions
    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape
    
    # Process with MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = hands.process(rgb_frame)
    
    # Draw the detection overlay (hand skeleton)
    if output.multi_hand_landmarks:
        for hand_landmarks in output.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=2)
            )
            
            lm = hand_landmarks.landmark
            # Define crucial fingertips and reference points
            # 4=Thumb, 8=Index, 12=Middle, 16=Ring, 20=Pinky, 9=Middle Knuckle (Palm center)
            thumb_tip = lm[4]
            index_tip = lm[8]
            middle_tip = lm[12]
            ring_tip = lm[16]
            pinky_tip = lm[20]
            palm_center = lm[9] 

            # --- CALCULATE DISTANCES ---
            # Distance from thumb to other fingers (for clicks and fist detection)
            dist_idx, idx_p, thumb_p = get_distance(index_tip, thumb_tip, frame_w, frame_h)
            dist_mid, _, _ = get_distance(middle_tip, thumb_tip, frame_w, frame_h)
            dist_ring, _, _ = get_distance(ring_tip, thumb_tip, frame_w, frame_h)
            dist_pinky, pinky_p, _ = get_distance(pinky_tip, thumb_tip, frame_w, frame_h)
            
            # Get palm center Y coordinate for scrolling direction
            palm_y_pixel = int(palm_center.y * frame_h)
            
            current_time = time.time()

            # --- LOGIC: CHECK SCROLL MODE (FIST) ---
            # If all fingertips are close to the thumb tip, activate scroll mode
            if (dist_idx < FIST_THRESHOLD and dist_mid < FIST_THRESHOLD and 
                dist_ring < FIST_THRESHOLD and dist_pinky < FIST_THRESHOLD):
                scroll_mode_active = True
                cv2.putText(frame, "MODE: SCROLLING (Move Fist Up/Down)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            else:
                scroll_mode_active = False
                cv2.putText(frame, "MODE: CURSOR & CLICK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # --- PERFORM ACTIONS BASED ON MODE ---
            
            if scroll_mode_active:
                # --- SCROLLING BEHAVIOR ---
                # Define neutral zone in middle of screen (between 40% and 60% height)
                upper_bound = frame_h * 0.4
                lower_bound = frame_h * 0.6

                if palm_y_pixel < upper_bound:
                    # Hand is in upper part of screen -> Scroll UP
                    pyautogui.scroll(SCROLL_SPEED)
                    cv2.putText(frame, "SCROLL UP", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                elif palm_y_pixel > lower_bound:
                    # Hand is in lower part of screen -> Scroll DOWN
                    pyautogui.scroll(-SCROLL_SPEED)
                    cv2.putText(frame, "SCROLL DOWN", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            else:
                # --- CURSOR AND CLICK BEHAVIOR ---
                
                # 1. Move Mouse (Index finger tip - ID 8)
                # Using a smaller "bounding box" to reach screen edges easily
                margin = 100 
                index_x_pix = idx_p[0]
                index_y_pix = idx_p[1]

                # Map coordinates with margins
                screen_x = np.interp(index_x_pix, (margin, frame_w - margin), (0, screen_w))
                screen_y = np.interp(index_y_pix, (margin, frame_h - margin), (0, screen_h))
                
                # Smooth movement slightly (optional, can remove if laggy)
                # pyautogui.moveTo(screen_x, screen_y) # Instant
                pyautogui.moveTo(screen_x, screen_y, duration=0.1) # Smoother

                # 2. Right Click Check (Thumb + Index Pinch)
                if dist_idx < CLICK_THRESHOLD:
                    if current_time - last_click_time > CLICK_COOLDOWN:
                        pyautogui.rightClick()
                        last_click_time = current_time
                        # Visual feedback
                        cv2.circle(frame, idx_p, 15, (255, 0, 0), cv2.FILLED) # Blue click

                # 3. Left Click Check (Thumb + Pinky Pinch)
                elif dist_pinky < CLICK_THRESHOLD:
                     if current_time - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = current_time
                        # Visual feedback
                        cv2.circle(frame, pinky_p, 15, (0, 255, 0), cv2.FILLED) # Green click

    # Show final frame
    cv2.imshow('Advanced AI Mouse', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()