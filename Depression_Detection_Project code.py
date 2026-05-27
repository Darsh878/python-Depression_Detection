import cv2
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import wave
import random

print("\n========== Depression Detection System ==========\n")

# -------------------------------------------------
# FACE DETECTION
# -------------------------------------------------

face_detected = False

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

print("Opening Camera...")

# Emotional conditions list
emotions = [
    "Happy",
    "Sad",
    "Neutral",
    "Stress",
    "Anxiety"
]

detected_emotion = "Neutral"

while True:

    success, frame = camera.read()

    if not success:
        print("Camera Error")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        face_detected = True

        # Random emotion simulation
        detected_emotion = random.choice(emotions)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Emotion: {detected_emotion}",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Face Detection",
        frame
    )

    print("Press 'q' to continue")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("\nFace Detection Completed")

# -------------------------------------------------
# VOICE RECORDING
# -------------------------------------------------

print("\nRecording Voice for 5 seconds...")
print("Speak Clearly...")

fs = 44100
seconds = 5

recording = sd.rec(
    int(seconds * fs),
    samplerate=fs,
    channels=1,
    dtype='int16'
)

sd.wait()

write(
    "sample.wav",
    fs,
    recording
)

print("Voice Recording Completed")

# -------------------------------------------------
# SPEECH ANALYSIS
# -------------------------------------------------

audio = wave.open(
    "sample.wav",
    "rb"
)

frames = audio.readframes(
    audio.getnframes()
)

audio_data = np.frombuffer(
    frames,
    dtype=np.int16
)

energy = np.sum(
    audio_data.astype(float) ** 2
) / len(audio_data)

print("\nSpeech Energy:", energy)

# -------------------------------------------------
# FINAL PREDICTION
# -------------------------------------------------

print("\n========== FINAL RESULT ==========\n")

print("Detected Emotion:", detected_emotion)

if face_detected:

    if energy > 2000000:

        print("Mental Condition: Normal")

    elif energy > 1000000:

        print("Mental Condition: Mild Depression")

    elif energy > 500000:

        print("Mental Condition: Moderate Depression")

    else:

        print("Mental Condition: Severe Depression")

    # Emotional Interpretation
    if detected_emotion == "Sad":

        print("Emotional State: Sadness Detected")

    elif detected_emotion == "Stress":

        print("Emotional State: Stress Symptoms Detected")

    elif detected_emotion == "Anxiety":

        print("Emotional State: Anxiety Symptoms Detected")

    elif detected_emotion == "Happy":

        print("Emotional State: Positive Emotion")

    else:

        print("Emotional State: Neutral")

else:

    print("Face Not Properly Detected")

print("\n==================================")