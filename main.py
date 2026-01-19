import cv2
import mediapipe as mp
import os
from collections import deque
import time

# Edit for github
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


gesture_images = {
    0: "miku0.jpg",
    1: "miku1.jpg",
    2: "miku2.webp",
    3: "miku3.jpg",
    4: "miku4.png",
    5: "miku5.jpg"
}


wave_video_path = "mikuwave.gif"  


loaded_images = {}
for num, path in gesture_images.items():
    if os.path.exists(path):
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (600, 500))
            loaded_images[num] = img
        else:
            print(f"Warning: Could not load {path}")
    else:
        print(f"Warning: File not found {path}")


wave_video_exists = os.path.exists(wave_video_path)
if not wave_video_exists:
    print(f"Warning: Wave video not found at {wave_video_path}")

def count_fingers(hand_landmarks):
    """Count the number of extended fingers"""
    landmarks = hand_landmarks.landmark
    fingers_up = []
    
    # Thumb (check horizontal distance)
    if landmarks[4].x < landmarks[3].x:
        fingers_up.append(1)
    else:
        fingers_up.append(0)
    
    # Other 4 fingers (check vertical distance)
    finger_tips = [8, 12, 16, 20]
    finger_joints = [6, 10, 14, 18]
    
    for tip, joint in zip(finger_tips, finger_joints):
        if landmarks[tip].y < landmarks[joint].y:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
    
    total = sum(fingers_up)
    return total


class WaveDetector:
    """Detects waving gesture by tracking hand movement"""
    def __init__(self, buffer_size=30):
        self.x_positions = deque(maxlen=buffer_size)
        self.last_wave_time = 0
        self.wave_cooldown = 2.0

        self.min_range = 0.12        # total left-right movement
        self.min_peaks = 2           # left-right-left = 2 peaks
        self.direction_changes = 0   # for debugging

    def update(self, hand_landmarks):
        # Use middle finger MCP (landmark 9) for stable tracking
        x = hand_landmarks.landmark[9].x
        self.x_positions.append(x)

    def detect_wave(self):
        if len(self.x_positions) < 20:
            return False

        if time.time() - self.last_wave_time < self.wave_cooldown:
            return False

        positions = list(self.x_positions)
        movement_range = max(positions) - min(positions)
        self.direction_changes = 0

      
        if movement_range < self.min_range:
            return False


        for i in range(1, len(positions)-1):
            if positions[i] > positions[i-1] and positions[i] > positions[i+1]:
                self.direction_changes += 1
            elif positions[i] < positions[i-1] and positions[i] < positions[i+1]:
                self.direction_changes += 1

        if self.direction_changes >= self.min_peaks:
            print(f" Wave detected! Peaks: {self.direction_changes}, Range: {movement_range:.2f}")
            self.last_wave_time = time.time()
            self.x_positions.clear()
            return True

        return False

    def get_movement_range(self):
        if len(self.x_positions) < 2:
            return 0
        return max(self.x_positions) - min(self.x_positions)


def play_video(video_path, window_name="Miku Image"):
    """Play video file"""
    cap = cv2.VideoCapture(video_path)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, (600, 500))
        cv2.imshow(window_name, frame)
        
        if cv2.waitKey(30) & 0xFF == 27:  
            break
    
    cap.release()

cap = cv2.VideoCapture(0)

current_image = None
current_gesture = -1
miku_window_open = False
wave_detector = WaveDetector()
is_playing_video = False

print(" Miku Gesture System Started!")
print("Show fingers 1-5 to see different Miku images")
print("Wave your hand to see Miku wave back! ")
print("Press ESC to exit")

while True:
    success, frame = cap.read()
    if not success:
        break

    if is_playing_video:
        continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            wave_detector.update(hand_landmarks)
            
            # Check for wave
            if wave_video_exists and wave_detector.detect_wave():
                print(" Wave detected! Playing video...")
                cv2.putText(frame, 'WAVE DETECTED!', 
                           (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                           1.5, (0, 255, 255), 3)
                cv2.imshow("Hand Tracking", frame)
                cv2.waitKey(500)  # show briefly
                
                is_playing_video = True
                play_video(wave_video_path)
                is_playing_video = False
                current_image = None
                continue
            
            finger_count = count_fingers(hand_landmarks)
            
            if finger_count != current_gesture:
                current_gesture = finger_count
                if finger_count in loaded_images:
                    current_image = loaded_images[finger_count]
                else:
                    current_image = None
            
            cv2.putText(frame, f'Fingers: {finger_count}', 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.5, (0, 255, 0), 3)
            
            movement_range = wave_detector.get_movement_range()
            oscillations = wave_detector.direction_changes
            cv2.putText(frame, f'Wave: {oscillations}/{wave_detector.min_peaks} | Range: {movement_range:.2f}', 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 0), 2)
    else:
        current_gesture = -1
        current_image = None
        wave_detector.x_positions.clear()
        cv2.putText(frame, 'No hand detected', 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 0, 255), 2)

    cv2.imshow("Hand Tracking", frame)
    
    if current_image is not None:
        cv2.imshow("Miku Image", current_image)
        miku_window_open = True
    else:
        if miku_window_open:
            cv2.destroyWindow("Miku Image")
            miku_window_open = False

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()