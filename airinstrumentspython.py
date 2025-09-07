# Air Instrument - A CV-based virtual instrument player
# Developed by Gemini
#
# This script uses computer vision to track the user's hands and allows them
# to play virtual instruments in the air.
#
# Libraries required: opencv-python, mediapipe, pygame, numpy

import cv2
import mediapipe as mp
import numpy as np
import pygame
import os
import math
import time
import wave

# --- GLOBAL CONSTANTS ---
# Screen dimensions
WIDTH, HEIGHT = 1280, 720

# Colors (B, G, R)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
BLUE = (255, 100, 100)
GREEN = (100, 255, 100)
RED = (100, 100, 255)
CYAN = (255, 255, 100)
PURPLE = (255, 100, 255)

# --- INITIALIZATION ---
def setup_environment():
    """Creates necessary directories and placeholder sound files if they don't exist."""
    print("Setting up environment...")
    # Create main sounds directory
    if not os.path.exists('sounds'):
        os.makedirs('sounds')

    # Create subdirectories for instruments
    piano_dir = 'sounds/piano'
    drums_dir = 'sounds/drums'
    if not os.path.exists(piano_dir):
        os.makedirs(piano_dir)
    if not os.path.exists(drums_dir):
        os.makedirs(drums_dir)

    # --- Placeholder sound file creation ---
    def create_placeholder_wav(filepath):
        """Creates a short, silent WAV file."""
        if os.path.exists(filepath):
            return
        try:
            with wave.open(filepath, 'wb') as wf:
                wf.setnchannels(1)  # Mono
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(44100)  # CD quality
                wf.writeframes(b'\x00\x00' * 4410) # 0.1 seconds of silence
            print(f"Created placeholder sound: {filepath}")
        except Exception as e:
            print(f"Could not create placeholder file {filepath}: {e}")

    # Create placeholder files
    create_placeholder_wav(os.path.join(piano_dir, 'C4.wav'))
    create_placeholder_wav(os.path.join(piano_dir, 'D4.wav'))
    create_placeholder_wav(os.path.join(piano_dir, 'E4.wav'))
    create_placeholder_wav(os.path.join(piano_dir, 'F4.wav'))
    create_placeholder_wav(os.path.join(drums_dir, 'kick.wav'))
    create_placeholder_wav(os.path.join(drums_dir, 'snare.wav'))
    create_placeholder_wav(os.path.join(drums_dir, 'hihat.wav'))
    print("Environment setup complete.")


# Call setup function at the start
setup_environment()

# --- PYGAME FOR AUDIO ---
try:
    pygame.mixer.init()
    print("Pygame mixer initialized successfully.")
except pygame.error as e:
    print(f"Error initializing pygame mixer: {e}")
    print("Audio will not be available. Please check your audio drivers.")
    # A dummy mixer object to prevent crashes if initialization fails
    class DummyMixer:
        def Sound(self, *args):
            return DummySound()
    class DummySound:
        def play(self, *args):
            pass
    pygame.mixer = DummyMixer()


def load_sounds(instrument_path, file_names):
    """Loads sound files into a dictionary."""
    sounds = {}
    for name in file_names:
        path = os.path.join(instrument_path, f"{name}.wav")
        if os.path.exists(path):
            try:
                sounds[name] = pygame.mixer.Sound(path)
            except pygame.error as e:
                print(f"Could not load sound {path}: {e}")
                sounds[name] = None
        else:
            print(f"Warning: Sound file not found at {path}")
            sounds[name] = None
    return sounds

# Load instrument sounds
PIANO_NOTES = ['C4', 'D4', 'E4', 'F4', 'G4', 'A4', 'B4', 'C5']
DRUM_SOUNDS = ['kick', 'snare', 'hihat', 'crash']

piano_sounds = load_sounds('sounds/piano', PIANO_NOTES)
drum_sounds = load_sounds('sounds/drums', DRUM_SOUNDS)


# --- MEDIAPIPE FOR HAND TRACKING ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils

# --- INSTRUMENT DEFINITIONS ---
class PianoKey:
    """Represents a single key on the virtual piano."""
    def __init__(self, x, y, w, h, note, color=WHITE):
        self.rect = pygame.Rect(x, y, w, h)
        self.note = note
        self.color = color
        self.is_pressed = False
        self.press_time = 0

    def draw(self, image):
        color = GREEN if self.is_pressed else self.color
        cv2.rectangle(image, (self.rect.x, self.rect.y), (self.rect.right, self.rect.bottom), color, -1)
        cv2.rectangle(image, (self.rect.x, self.rect.y), (self.rect.right, self.rect.bottom), BLACK, 2)
        cv2.putText(image, self.note, (self.rect.x + 15, self.rect.y + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, BLACK, 2)
        
        # Fade out effect
        if self.is_pressed and time.time() - self.press_time > 0.2:
            self.is_pressed = False

    def check_press(self, fingertip_pos, fingertip_z):
        """Checks if a fingertip is pressing the key."""
        if self.rect.collidepoint(fingertip_pos) and fingertip_z < -0.05: # Z-threshold for press
            if not self.is_pressed:
                self.is_pressed = True
                self.press_time = time.time()
                sound = piano_sounds.get(self.note)
                if sound:
                    sound.play()
                return True
        return False

class Drum:
    """Represents a single drum or cymbal."""
    def __init__(self, x, y, radius, sound, color=BLUE):
        self.center = (x, y)
        self.radius = radius
        self.sound = sound
        self.color = color
        self.hit_alpha = 0  # For visual feedback

    def draw(self, image):
        # Draw the main drum circle
        cv2.circle(image, self.center, self.radius, self.color, -1)
        cv2.circle(image, self.center, self.radius, BLACK, 3)
        cv2.putText(image, self.sound, (self.center[0] - 30, self.center[1] + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, BLACK, 2)

        # Draw hit effect if active
        if self.hit_alpha > 0:
            overlay = image.copy()
            cv2.circle(overlay, self.center, self.radius, (255, 255, 255), -1)
            image = cv2.addWeighted(overlay, self.hit_alpha, image, 1 - self.hit_alpha, 0)
            self.hit_alpha -= 0.1 # Fade out
        return image


    def check_hit(self, hand_pos, hand_velocity):
        """Checks if a hand hits the drum."""
        dist = math.hypot(hand_pos[0] - self.center[0], hand_pos[1] - self.center[1])
        if dist < self.radius and hand_velocity > 30: # Velocity threshold for hit
            self.hit_alpha = 0.8
            sound = drum_sounds.get(self.sound)
            if sound:
                sound.play()
            return True
        return False


# --- UI ELEMENTS ---
class Button:
    """A simple button for the UI."""
    def __init__(self, x, y, w, h, text):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text

    def draw(self, image, is_active=False):
        color = GREEN if is_active else GRAY
        cv2.rectangle(image, (self.rect.x, self.rect.y), (self.rect.right, self.rect.bottom), color, -1)
        cv2.rectangle(image, (self.rect.x, self.rect.y), (self.rect.right, self.rect.bottom), BLACK, 2)
        cv2.putText(image, self.text, (self.rect.x + 20, self.rect.y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, BLACK, 2)

    def is_hovered(self, point):
        return self.rect.collidepoint(point)

# --- MAIN APPLICATION CLASS ---
class AirInstrumentApp:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

        self.current_instrument = 'piano'
        self.last_hand_positions = {} # To calculate velocity {hand_id: (x, y, t)}

        self._create_instruments()
        self._create_ui()

    def _create_instruments(self):
        # Create Piano
        self.piano_keys = []
        key_width = WIDTH // len(PIANO_NOTES)
        for i, note in enumerate(PIANO_NOTES):
            self.piano_keys.append(PianoKey(i * key_width, HEIGHT - 200, key_width, 200, note))
        
        # Create Drums
        self.drums = [
            Drum(WIDTH // 4, HEIGHT // 2, 80, 'kick', RED),
            Drum(WIDTH - WIDTH // 4, HEIGHT // 2, 80, 'snare', CYAN),
            Drum(WIDTH // 2, HEIGHT // 3, 60, 'hihat', PURPLE),
            Drum(WIDTH - WIDTH // 4, HEIGHT // 3 - 100, 100, 'crash', (0, 165, 255)) # Orange
        ]

    def _create_ui(self):
        self.piano_button = Button(10, 10, 180, 60, "Piano")
        self.drum_button = Button(200, 10, 180, 60, "Drums")

    def run(self):
        """Main application loop."""
        while self.cap.isOpened():
            success, image = self.cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Flip the image horizontally for a mirror-like effect
            image = cv2.flip(image, 1)

            # Process image with MediaPipe
            image.flags.writeable = False
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)
            image.flags.writeable = True

            # Draw UI
            self.piano_button.draw(image, self.current_instrument == 'piano')
            self.drum_button.draw(image, self.current_instrument == 'drums')
            
            # Draw and handle instrument logic
            if self.current_instrument == 'piano':
                for key in self.piano_keys:
                    key.draw(image)
            else: # drums
                for drum in self.drums:
                    image = drum.draw(image)

            # Handle hand tracking results
            if results.multi_hand_landmarks:
                self._handle_hands(results, image)
            
            # Display the image
            cv2.imshow('Air Instrument - by Gemini', image)

            # Exit condition
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

        self.cleanup()

    def _handle_hands(self, results, image):
        """Processes detected hands, their landmarks and gestures."""
        for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Get landmark positions in screen coordinates
            landmarks = {id: (int(lm.x * WIDTH), int(lm.y * HEIGHT), lm.z) for id, lm in enumerate(hand_landmarks.landmark)}

            # --- Handle Instrument Logic ---
            if self.current_instrument == 'piano':
                fingertip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                fingertip_pos = (fingertip[0], fingertip[1])
                fingertip_z = fingertip[2]
                for key in self.piano_keys:
                    key.check_press(fingertip_pos, fingertip_z)
            
            elif self.current_instrument == 'drums':
                wrist = landmarks[mp_hands.HandLandmark.WRIST]
                wrist_pos = (wrist[0], wrist[1])
                
                # Calculate velocity
                current_time = time.time()
                last_pos_time = self.last_hand_positions.get(hand_id)
                velocity = 0
                if last_pos_time:
                    dx = wrist_pos[0] - last_pos_time[0]
                    dy = wrist_pos[1] - last_pos_time[1]
                    dt = current_time - last_pos_time[2]
                    if dt > 0:
                        velocity = math.hypot(dx, dy) / dt / 10 # Scale down

                self.last_hand_positions[hand_id] = (wrist_pos[0], wrist_pos[1], current_time)

                for drum in self.drums:
                    drum.check_hit(wrist_pos, velocity)

            # --- Handle UI Interaction (Button Clicks) ---
            # Use index finger tip to select
            fingertip_pos_ui = (landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP][0], 
                                landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP][1])
            if self.piano_button.is_hovered(fingertip_pos_ui):
                self.current_instrument = 'piano'
            elif self.drum_button.is_hovered(fingertip_pos_ui):
                self.current_instrument = 'drums'


    def cleanup(self):
        """Releases resources."""
        self.cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        print("Application closed.")

# --- SCRIPT ENTRY POINT ---
if __name__ == '__main__':
    app = AirInstrumentApp()
    app.run()
