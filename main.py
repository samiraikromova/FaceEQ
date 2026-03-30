import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import soundfile as sf
import threading
import os
import sys
import time

# --- config ---
TRACK       = "track.ogg"
YAW_DEAD    = 5.0
PITCH_DEAD  = 5.0
SCRUB_SPEED = 0.3
MIN_SPEED   = 0.4
MAX_SPEED   = 2.5
SMOOTH      = 0.3

# --- load audio into memory ---
if not os.path.exists(TRACK):
    print(f"[!] Drop {TRACK} in this folder.")
    sys.exit(1)

audio_data, sample_rate = sf.read(TRACK, dtype='float32')
if audio_data.ndim == 1:
    audio_data = np.stack([audio_data, audio_data], axis=1)

TOTAL_SAMPLES = len(audio_data)
DURATION      = TOTAL_SAMPLES / sample_rate

# --- playback state (shared between audio thread and main) ---
state = {
    'pos':     0,        # current sample index
    'speed':   1.0,      # playback speed multiplier
    'playing': True,
    'lock':    threading.Lock()
}


def audio_callback(outdata, frames, time_info, status):
    with state['lock']:
        pos   = state['pos']
        speed = state['speed']
        play  = state['playing']

    if not play:
        outdata[:] = 0
        return

    # how many source samples we need to fill `frames` output frames at `speed`
    src_needed = int(frames * speed)
    end = pos + src_needed

    if end >= TOTAL_SAMPLES:
        end = TOTAL_SAMPLES

    chunk = audio_data[pos:end]

    if len(chunk) == 0:
        outdata[:] = 0
        return

    # resample chunk to exactly `frames` via linear interpolation — this IS the speed change
    indices     = np.linspace(0, len(chunk) - 1, frames)
    left        = np.interp(indices, np.arange(len(chunk)), chunk[:, 0])
    right       = np.interp(indices, np.arange(len(chunk)), chunk[:, 1])
    outdata[:, 0] = left
    outdata[:, 1] = right

    with state['lock']:
        state['pos'] = min(end, TOTAL_SAMPLES - 1)


stream = sd.OutputStream(
    samplerate=sample_rate,
    channels=2,
    callback=audio_callback,
    blocksize=2048
)
stream.start()

# --- camera ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("ERROR: No webcam found.")
    sys.exit(1)

ret, test_frame = cap.read()
if not ret:
    print("ERROR: Camera read failed.")
    sys.exit(1)
FRAME_H, FRAME_W = test_frame.shape[:2]

# --- mediapipe ---
mp_face   = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

NOSE_TIP = 1
CHIN     = 152
L_EYE    = 33
R_EYE    = 263
FOREHEAD = 10

smooth_yaw   = 0.0
smooth_pitch = 0.0
current_yaw  = 0.0
current_pitch = 0.0


def get_head_angles(lm):
    nose     = lm[NOSE_TIP]
    l_eye    = lm[L_EYE]
    r_eye    = lm[R_EYE]
    forehead = lm[FOREHEAD]
    chin     = lm[CHIN]

    eye_mid_x = (l_eye.x + r_eye.x) / 2
    eye_dist  = abs(r_eye.x - l_eye.x)
    yaw = ((nose.x - eye_mid_x) / eye_dist * 60) if eye_dist > 0 else 0

    nose_to_chin     = chin.y - nose.y
    forehead_to_nose = nose.y - forehead.y
    pitch = ((nose_to_chin / forehead_to_nose - 1.0) * 40) if forehead_to_nose > 0 else 0

    return yaw, pitch


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 60}:{s % 60:02d}"


def draw_progress(frame, pos_s, dur):
    bx, by = 55, FRAME_H - 52
    bw, bh = FRAME_W - 110, 8
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (28, 28, 36), -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (55, 55, 70), 1)
    fill = int(bw * np.clip(pos_s / max(dur, 1), 0, 1))
    if fill > 0:
        cv2.rectangle(frame, (bx, by), (bx + fill, by + bh), (255, 195, 45), -1)
    px = bx + fill
    cv2.line(frame, (px, by - 7), (px, by + bh + 7), (255, 255, 255), 2)
    cv2.putText(frame, fmt_time(pos_s), (bx, by + bh + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, fmt_time(dur), (bx + bw - 28, by + bh + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 160), 1, cv2.LINE_AA)


def draw_speed_dial(frame, speed):
    cx, cy, r = FRAME_W - 72, FRAME_H - 110, 44
    cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, 270, (30, 30, 40), 9)
    norm  = (speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)
    angle = int(270 * np.clip(norm, 0, 1))
    col   = (80, 190, 255) if speed < 0.95 else (255, 180, 45) if speed < 1.5 else (255, 70, 80)
    if angle > 0:
        cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, angle, col, 9)
    txt = f"{speed:.2f}x"
    tw  = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0][0]
    cv2.putText(frame, txt, (cx - tw // 2, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "SPEED", (cx - 25, cy - r - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 90, 110), 1, cv2.LINE_AA)


def draw_gauge(frame, yaw, pitch):
    cx, cy, r = FRAME_W - 80, 80, 50
    cv2.circle(frame, (cx, cy), r, (40, 40, 50), -1)
    cv2.circle(frame, (cx, cy), r, (80, 80, 100), 2)
    cv2.line(frame, (cx - r, cy), (cx + r, cy), (60, 60, 75), 1)
    cv2.line(frame, (cx, cy - r), (cx, cy + r), (60, 60, 75), 1)
    dz_r = int(r * (YAW_DEAD / 30.0))
    cv2.circle(frame, (cx, cy), dz_r, (70, 70, 90), 1)
    dot_x = int(cx + np.clip(yaw / 30.0, -1, 1) * r)
    dot_y = int(cy - np.clip(pitch / 20.0, -1, 1) * r)
    in_dz = abs(yaw) < YAW_DEAD and abs(pitch) < PITCH_DEAD
    col   = (120, 120, 140) if in_dz else (255, 195, 45)
    cv2.circle(frame, (dot_x, dot_y), 7, col, -1)


def draw_yaw_bar(frame, yaw):
    cx, cy, half = FRAME_W // 2, FRAME_H - 88, 110
    cv2.rectangle(frame, (cx - half, cy - 5), (cx + half, cy + 5), (28, 28, 36), -1)
    cv2.rectangle(frame, (cx - half, cy - 5), (cx + half, cy + 5), (55, 55, 70), 1)
    cv2.line(frame, (cx, cy - 9), (cx, cy + 9), (55, 55, 70), 1)
    dot_x = cx + int(np.clip(yaw / 30.0, -1, 1) * half)
    col   = (100, 240, 140) if abs(yaw) < YAW_DEAD * 1.5 else (255, 195, 45)
    cv2.circle(frame, (dot_x, cy), 8, col, -1)
    cv2.putText(frame, "<  SCRUB  >", (cx - 42, cy - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 100), 1, cv2.LINE_AA)


print("FaceEQ running — turn head to scrub, tilt to change speed.")
print("SPACE = pause/play   R = reset   Q = quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    overlay = np.zeros_like(frame)
    frame   = cv2.addWeighted(frame, 0.72, overlay, 0.28, 0)

    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    face_found = False

    if results.multi_face_landmarks:
        face_found = True
        lm = results.multi_face_landmarks[0].landmark

        raw_yaw, raw_pitch = get_head_angles(lm)
        smooth_yaw   += SMOOTH * (raw_yaw   - smooth_yaw)
        smooth_pitch += SMOOTH * (raw_pitch - smooth_pitch)
        current_yaw   = smooth_yaw
        current_pitch = smooth_pitch

        with state['lock']:
            playing = state['playing']
            cur_pos = state['pos']

        # yaw → scrub
        if abs(current_yaw) > YAW_DEAD and playing:
            scrub  = current_yaw - (YAW_DEAD if current_yaw > 0 else -YAW_DEAD)
            delta  = int((scrub / 25.0) * SCRUB_SPEED * sample_rate)
            new_pos = int(np.clip(cur_pos + delta, 0, TOTAL_SAMPLES - 1))
            with state['lock']:
                state['pos'] = new_pos

        # pitch → real speed
        if abs(current_pitch) > PITCH_DEAD:
            amt    = current_pitch - (PITCH_DEAD if current_pitch > 0 else -PITCH_DEAD)
            # pitch up = positive amt = faster
            offset = (amt / 20.0) * (MAX_SPEED - 1.0)
            spd    = float(np.clip(1.0 + offset, MIN_SPEED, MAX_SPEED))
        else:
            spd = 1.0

        with state['lock']:
            state['speed'] = spd

        # nose marker
        nx = int(lm[NOSE_TIP].x * FRAME_W)
        ny = int(lm[NOSE_TIP].y * FRAME_H)
        cv2.circle(frame, (nx, ny), 5, (255, 195, 45), -1)
        cv2.circle(frame, (nx, ny), 9, (255, 195, 45), 1)

    # read state for display
    with state['lock']:
        cur_pos   = state['pos']
        cur_speed = state['speed']
        playing   = state['playing']

    pos_s = cur_pos / sample_rate

    # --- UI ---
    cv2.putText(frame, "FACE", (18, 38),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, (255, 195, 45), 1, cv2.LINE_AA)
    cv2.putText(frame, "EQ", (18, 64),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, (240, 240, 240), 1, cv2.LINE_AA)

    tstr = f"{fmt_time(pos_s)}  /  {fmt_time(DURATION)}"
    tw   = cv2.getTextSize(tstr, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
    cv2.putText(frame, tstr, (FRAME_W // 2 - tw // 2, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 210), 1, cv2.LINE_AA)

    status = "PLAYING" if playing else "PAUSED"
    scol   = (100, 240, 140) if playing else (60, 80, 255)
    cv2.putText(frame, status, (18, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, scol, 1, cv2.LINE_AA)

    if not face_found:
        cv2.putText(frame, "NO FACE — CENTER UP", (18, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 80, 255), 1, cv2.LINE_AA)

    if abs(current_yaw) > YAW_DEAD:
        direction = ">> FORWARD" if current_yaw > 0 else "<< REWIND"
        cv2.putText(frame, direction, (18, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 195, 45), 1, cv2.LINE_AA)

    if abs(current_pitch) > PITCH_DEAD:
        spd_hint = "^ FASTER" if current_pitch < -PITCH_DEAD else "v SLOWER"
        cv2.putText(frame, spd_hint, (18, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 190, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"yaw {current_yaw:+.1f}   pitch {current_pitch:+.1f}",
                (18, FRAME_H - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (65, 65, 85), 1, cv2.LINE_AA)

    cv2.putText(frame, "SPACE pause   R reset   Q quit",
                (18, FRAME_H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 75), 1, cv2.LINE_AA)

    draw_progress(frame, pos_s, DURATION)
    draw_speed_dial(frame, cur_speed)
    draw_gauge(frame, current_yaw, current_pitch)
    draw_yaw_bar(frame, current_yaw)

    cv2.imshow("FaceEQ", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        with state['lock']:
            state['playing'] = not state['playing']
    elif key == ord('r'):
        with state['lock']:
            state['pos'] = 0

stream.stop()
stream.close()
cap.release()
cv2.destroyAllWindows()