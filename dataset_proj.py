import cv2
import os
import re
import time

# =============================================================================
# Linux-Compatible Version
# =============================================================================

# --- Configuration ---
DATA_DIR = './_data'
os.makedirs(DATA_DIR, exist_ok=True)

CLASS_MAP = {
    "peace_right": (0, "peace_right"),
    "peace_left": (1, "peace_left"),
    "stop_right": (2, "stop_right"),
    "stop_left": (3, "stop_left"),
    "thumbs_up_right": (4, "thumbs_up_right"),
    "thumbs_up_left": (5, "thumbs_up_left"),
    "fist_right": (6, "fist_right"),
    "fist_left": (7, "fist_left"),
}

dataset_size = 1500
ID_NO = 14  # Your personal ID

# --- Helpers ---
def find_start_index(dirpath, id_no, class_name):
    if not os.path.exists(dirpath):
        return 0
    pattern = re.compile(rf"^{re.escape(str(id_no))}_{re.escape(class_name)}_(\d+)\.jpg$")
    max_idx = -1
    for fname in os.listdir(dirpath):
        m = pattern.match(fname)
        if m:
            try:
                idx = int(m.group(1))
                if idx > max_idx:
                    max_idx = idx
            except:
                pass
    return max_idx + 1

# =============================================================================
# Linux Camera Fix
# Linux needs CAP_V4L2 to avoid "select timeout" or black camera feed.
# =============================================================================

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# ROI rectangle
RECT_W, RECT_H = 192, 168
X, Y = 100, 100
X2, Y2 = X + RECT_W, Y + RECT_H

# --- Buttons ---
buttons = {
    "peace_right": (10, 50, 170, 90),
    "peace_left": (190, 50, 350, 90),
    "stop_right": (370, 50, 530, 90),
    "stop_left": (550, 50, 710, 90),
    "thumbs_up_right": (10, 100, 170, 140),
    "thumbs_up_left": (190, 100, 350, 140),
    "fist_right": (370, 100, 530, 140),
    "fist_left": (550, 100, 710, 140),
    "quit": (740, 50, 830, 90)
}

active_class = None
exit_all = False

# --- Mouse click callback ---
def mouse_click(event, x, y, flags, param):
    global active_class, exit_all
    if event == cv2.EVENT_LBUTTONDOWN:
        for cname, (x1, y1, x2, y2) in buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if cname == "quit":
                    exit_all = True
                else:
                    active_class = cname
                break

cv2.namedWindow("Data Collection", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Data Collection", mouse_click)

print("✅ Camera opened. Click a gesture button to start capturing.")

# =============================================================================
# Main Loop
# =============================================================================
while not exit_all:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed.")
        break

    frame = cv2.flip(frame, 1)

    # ROI box
    cv2.rectangle(frame, (X, Y), (X2, Y2), (255, 0, 0), 2)

    # Draw all buttons
    for cname, (x1, y1, x2, y2) in buttons.items():
        color = (0, 200, 0) if active_class == cname else (200, 200, 200)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.putText(frame, cname, (x1 + 5, y2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    cv2.imshow("Data Collection", frame)

    # Linux note: waitKey(1) MUST be present or window freezes
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        exit_all = True

    # If user clicked a gesture button
    if active_class:
        class_name = active_class
        class_dir = os.path.join(DATA_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)

        start_idx = find_start_index(class_dir, ID_NO, class_name)
        print(f"\n📸 Collecting {dataset_size} images for '{class_name}'...")

        saved = 0
        while saved < dataset_size and not exit_all:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            roi = frame[Y:Y2, X:X2]
            roi = cv2.resize(roi, (RECT_W, RECT_H))

            idx = start_idx + saved
            filename = f"{ID_NO}_{class_name}_{idx:03d}.jpg"
            filepath = os.path.join(class_dir, filename)
            cv2.imwrite(filepath, roi)
            saved += 1

            # Feedback box
            cv2.rectangle(frame, (X, Y), (X2, Y2), (0, 255, 0), 2)
            cv2.putText(frame,
                        f"{class_name}: {saved}/{dataset_size}",
                        (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

            # Draw buttons during collection
            for cname, (x1, y1, x2, y2) in buttons.items():
                color = (0, 200, 0) if active_class == cname else (200, 200, 200)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                cv2.putText(frame, cname, (x1 + 5, y2 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

            cv2.imshow("Data Collection", frame)

            # Linux: waitKey must always be >0
            if cv2.waitKey(1) & 0xFF == ord('q'):
                exit_all = True
                break

            time.sleep(0.03)

        print(f"✅ Finished '{class_name}'.\n")
        active_class = None

cap.release()
cv2.destroyAllWindows()
print("🎉 Data collection complete!")
