"""
Smart Brightness Controller - Controls screen brightness using hand gestures and voice commands.
Features:
  - Hand gesture recognition for brightness control
  - Voice command support
  - Adaptive brightness mode
  - Night mode with color filter
"""

import cv2
import mediapipe as mp
import numpy as np
import screen_brightness_control as sbc
import speech_recognition as sr
import datetime
import threading

# ==================== CONFIGURATION ====================
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7

INITIAL_BRIGHTNESS = 50
MIN_DISTANCE = 10
MAX_DISTANCE = 200

# ==================== INITIALIZATION ====================
cap = cv2.VideoCapture(0)
cap.set(3, CAMERA_WIDTH)
cap.set(4, CAMERA_HEIGHT)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=MIN_DETECTION_CONFIDENCE, 
                       min_tracking_confidence=MIN_TRACKING_CONFIDENCE)
mp_draw = mp.solutions.drawing_utils

brightness = INITIAL_BRIGHTNESS
adaptive_brightness_enabled = True
night_mode_enabled = False
recognizer = sr.Recognizer()  
voice_mode_enabled = False
voice_listener_stop = None
voice_lock = threading.Lock()
last_applied_brightness = None


# ==================== UTILITY FUNCTIONS ====================

def is_night_time():
    """Check if current time is between 7 PM and 6 AM."""
    current_hour = datetime.datetime.now().hour
    return current_hour >= 19 or current_hour <= 6

def apply_night_filter(frame):
    """Apply a blue-tinted filter for night mode."""
    overlay = np.full(frame.shape, (30, 30, 100), dtype=np.uint8)
    return cv2.addWeighted(frame, 0.8, overlay, 0.2, 0)

def find_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return np.linalg.norm(np.array(p1) - np.array(p2))

def count_fingers(hand_landmarks):
    """Count the number of extended fingers."""
    tips = [4, 8, 12, 16, 20]
    # Count fingers (excluding thumb initially)
    count = sum(hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y for tip in tips[1:])
    # Check if thumb is extended
    thumb_tip, thumb_ip = hand_landmarks.landmark[4], hand_landmarks.landmark[3]
    if thumb_tip.x < thumb_ip.x:
        count += 1
    return count

def is_thumbs_up(hand_landmarks):
    """Detect if hand is in 'thumbs up' position."""
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    return thumb_tip.y < thumb_ip.y and thumb_tip.y < index_tip.y

def update_brightness(brightness_level):
    """Apply brightness level to the display."""
    global last_applied_brightness
    brightness_level = max(0, min(100, brightness_level))
    if last_applied_brightness == brightness_level:
        return
    try:
        sbc.set_brightness(brightness_level)
        last_applied_brightness = brightness_level
    except Exception as e:
        print(f"Error updating brightness: {e}")

def get_adaptive_brightness(frame):
    """Calculate recommended brightness based on frame luminosity."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    return int(np.interp(avg_brightness, [0, 255], [0, 100]))

# ==================== UI DISPLAY ====================

def draw_ui_panel(frame, brightness, adaptive_enabled, night_mode_enabled):
    """Draw a simple clean UI panel with brightness info."""
    h, w, _ = frame.shape
    
    # Draw semi-transparent background panel at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (15, 15, 15), -1)
    frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
    cv2.rectangle(frame, (0, 0), (w, 70), (80, 80, 80), 1)
    
    # Title
    cv2.putText(frame, "BRIGHTNESS", (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    # Brightness bar with percentage
    bar_width = 180
    bar_x = 15
    bar_y = 35
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 12), (40, 40, 40), 1)
    fill_width = int((brightness / 100) * bar_width)
    color = (0, int(brightness * 2.55), int(255 - brightness * 2.55))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + 12), color, -1)
    cv2.putText(frame, f"{brightness}%", (bar_x + bar_width + 10, bar_y + 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Mode status on right
    modes = []
    if adaptive_enabled:
        modes.append("Adaptive")
    if night_mode_enabled:
        modes.append("Night")
    text = "|".join(modes) if modes else "Manual"
    cv2.putText(frame, text, (w - 180, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
    
    return frame

def draw_info_panel(frame, voice_enabled):
    """Draw control instructions panel at bottom."""
    h, w, _ = frame.shape
    
    # Draw semi-transparent background panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 50), (w, h), (15, 15, 15), -1)
    frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
    cv2.rectangle(frame, (0, h - 50), (w, h), (80, 80, 80), 1)
    
    # Single line of controls
    voice_status = "ON" if voice_enabled else "OFF"
    cv2.putText(frame, f"Q=Quit  |  A=Adaptive  |  N=Night  |  V=Voice({voice_status})", (15, h - 18), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame

# ==================== VOICE COMMANDS ====================

def is_day_time():
    """Check if current time is between 6 AM and 7 PM."""
    current_hour = datetime.datetime.now().hour
    return 6 <= current_hour < 19

def process_voice_command(command):
    """Apply a parsed voice command to controller state."""
    global brightness, adaptive_brightness_enabled, night_mode_enabled

    with voice_lock:
        print(f"Command: {command}")

        if "increase" in command or "up" in command:
            brightness = min(brightness + 10, 100)
            print(f"Brightness: {brightness}%")
        elif "decrease" in command or "down" in command:
            brightness = max(brightness - 10, 0)
            print(f"Brightness: {brightness}%")
        elif "set" in command and "brightness" in command:
            nums = [int(s) for s in command.split() if s.isdigit()]
            if nums and 0 <= nums[0] <= 100:
                brightness = nums[0]
                print(f"Brightness set to {brightness}%")

        if "adaptive" in command and ("on" in command or "enable" in command):
            adaptive_brightness_enabled = True
            print("Adaptive mode ON")
        elif "adaptive" in command and ("off" in command or "disable" in command):
            adaptive_brightness_enabled = False
            print("Adaptive mode OFF")

        if "night" in command and ("on" in command or "enable" in command):
            night_mode_enabled = True
            print("Night mode ON")
        elif "night" in command and ("off" in command or "disable" in command):
            night_mode_enabled = False
            print("Night mode OFF")

        update_brightness(brightness)


def voice_callback(recognizer_instance, audio):
    """Background callback for speech recognition."""
    try:
        command = recognizer_instance.recognize_google(audio).lower()
        process_voice_command(command)
    except sr.UnknownValueError:
        pass
    except sr.RequestError:
        print("Voice service error")
    except Exception as e:
        print(f"Voice callback error: {e}")


def start_voice_listener():
    """Start non-blocking microphone listener."""
    global voice_listener_stop
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.3)
    voice_listener_stop = recognizer.listen_in_background(sr.Microphone(), voice_callback, phrase_time_limit=3)


def stop_voice_listener():
    """Stop non-blocking microphone listener."""
    global voice_listener_stop
    if voice_listener_stop:
        voice_listener_stop(wait_for_stop=False)
        voice_listener_stop = None

# ==================== MAIN LOOP ====================

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        # Update brightness from adaptive mode
        if adaptive_brightness_enabled:
            brightness = get_adaptive_brightness(frame)

        # Process hand gestures
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Draw hand skeleton
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Get gesture data
                finger_count = count_fingers(hand_landmarks)
                thumb_tip = hand_landmarks.landmark[4]
                index_tip = hand_landmarks.landmark[8]
                x1, y1 = int(thumb_tip.x * w), int(thumb_tip.y * h)
                x2, y2 = int(index_tip.x * w), int(index_tip.y * h)
                distance = find_distance((x1, y1), (x2, y2))

                # Gesture-to-brightness mapping
                if distance < 20:
                    brightness = 0  # Pinch gesture = off
                elif finger_count == 0:
                    brightness = 0  # Closed fist = off
                elif finger_count == 5:
                    brightness = 90  # Open hand = max
                elif is_thumbs_up(hand_landmarks):
                    brightness = 50  # Thumbs up = mid
                else:
                    # Map distance to brightness
                    brightness = int(np.interp(distance, [MIN_DISTANCE, MAX_DISTANCE], [0, 100]))

                update_brightness(brightness)

        # Apply night mode effects
        if night_mode_enabled:
            brightness = min(brightness, 40)
            frame = apply_night_filter(frame)

        # Draw enhanced UI
        frame = draw_ui_panel(frame, brightness, adaptive_brightness_enabled, night_mode_enabled)
        frame = draw_info_panel(frame, voice_mode_enabled)
        
        cv2.imshow("Brightness Control", frame)

        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            adaptive_brightness_enabled = not adaptive_brightness_enabled
            print(f"Adaptive mode: {'ON' if adaptive_brightness_enabled else 'OFF'}")
        elif key == ord('n'):
            night_mode_enabled = not night_mode_enabled
            print(f"Night mode: {'ON' if night_mode_enabled else 'OFF'}")
        elif key == ord('v'):
            voice_mode_enabled = not voice_mode_enabled
            if voice_mode_enabled:
                start_voice_listener()
                print("Voice mode: ON")
            else:
                stop_voice_listener()
                print("Voice mode: OFF")

finally:
    stop_voice_listener()
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")