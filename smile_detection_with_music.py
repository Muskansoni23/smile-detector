import cv2
import pygame

# Initialize pygame mixer for playing music
pygame.mixer.init()
pygame.mixer.music.load(r"C:/Users/HARSH/OneDrive/Desktop/smile_detection/with_smile.py/happy-happy-happy-song.mp3")  # Replace with your music file name

# Load Haar cascades for face and smile detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")

cap = cv2.VideoCapture(0)
song_playing = False  # Track if the song is currently playing

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    smile_detected = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 22)

        if len(smiles) > 0:
            smile_detected = True
            cv2.putText(frame, "SMILING", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "NO SMILE", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Control music playback based on smile detection
    if smile_detected and not song_playing:
        pygame.mixer.music.play(-1)  # Loop indefinitely
        song_playing = True
    elif not smile_detected and song_playing:
        pygame.mixer.music.stop()
        song_playing = False

    cv2.imshow("Smile Detection with Music Loop", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
