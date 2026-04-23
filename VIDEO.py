# import the necessary packages
import numpy as np
import argparse
import imutils
import time
import cv2
import os
import torch
from ultralytics import YOLO

# --- SLOWFAST AUTONOMOUS INTEGRATION ---
from A_Recognition import model as sf_model

# Load classes for SlowFast
sf_classes = []
with open(os.path.join('data', 'classes.txt'), 'r') as fp:
    for line in fp:
        if ',' in line:
            sf_classes.append(line.strip().split(',')[1])
        else:
            sf_classes.append(line.split()[1])
# ---------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("-c", "--confidence", type=float, default=0.5,
    help="minimum probability to filter weak detections")
args = vars(ap.parse_args())

# Global Generic Model for standard query searches
try:
    model_generic = YOLO("yolov8n.pt")
except:
    pass

LABELS_GENERIC = list(model_generic.names.values()) if 'model_generic' in locals() else []
np.random.seed(42)
COLORS_GENERIC = np.random.randint(0, 255, size=(max(100, len(LABELS_GENERIC)), 3), dtype="uint8")

def draw_alert(frame, text, y_offset, color=(0, 0, 255)):
    # Draw a striking alert on the frame
    cv2.putText(frame, text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

def Recognition(source, query, use_sf=True, use_fire=True, use_weapon=True, use_accident=True):
    print(f"[INFO] Initializing Video Engine. SF:{use_sf} Fire:{use_fire} Weapon:{use_weapon} Accident:{use_accident}")
    
    # Load requested threat models using PyTorch Hub for YOLOv5 native compatibility
    model_fire = torch.hub.load('.', 'custom', path='fire.pt', source='local') if use_fire else None
    model_weapon = torch.hub.load('.', 'custom', path='weapon.pt', source='local') if use_weapon else None
    model_accident = torch.hub.load('.', 'custom', path='ACCIDENT.pt', source='local') if use_accident else None

    # Clean up directories
    for img in os.listdir('static/unique'):
        os.remove(os.path.join('static/unique', img))
    for img in os.listdir('static/common'):
        os.remove(os.path.join('static/common', img))
        
    vs = cv2.VideoCapture(r'static/inputvideo/' + source)
    (W, H) = (None, None)
    width = int(vs.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vs.get(cv2.CAP_PROP_FRAME_HEIGHT))
    threshold = 20.

    writer = cv2.VideoWriter(
        r'static/outputvideo/' + source,
        cv2.VideoWriter_fourcc(*'H264'), 
        25, 
        (width, height)
    )
    
    ret, frame1 = vs.read()
    if not ret:
        print("[ERROR] Could not read video source.")
        return
    prev_frame = frame1

    a = 0
    b = 0
    
    query_lower = query.lower() if query else ""
    batch_frames = []
    
    # --- DEBOUNCING (TEMPORAL SMOOTHING) STATE ---
    action_history = []
    WARNING_THRESHOLD = 2  # Give small warning at time of now
    CONFIRMATION_THRESHOLD = 4  # 2 time of now
    
    count_of_threats = {}
    consecutive_detections = {"FIRE": 0, "WEAPON": 0, "ACCIDENT": 0}
    BOX_DETECTION_THRESHOLD = 3
    
    while True:
        loop_start_time = time.time()
        (grabbed, frame) = vs.read()
        if not grabbed:
            break

        if W is None or H is None:
            (H, W) = frame.shape[:2]

        is_target = False
        y_alert_offset = 80

        # ==========================================
        # 1. SLOWFAST DEBOUNCED ACTION RECOGNITION
        # ==========================================
        if use_sf:
            sf_frame = cv2.resize(frame, (112, 112))
            batch_frames.append(sf_frame)
            if len(batch_frames) > 8:
                batch_frames.pop(0)
                
            sf_action = "Normal"
            if len(batch_frames) == 8:
                X = np.array(batch_frames) / 255.0
                X = np.reshape(X, (1, 8, 112, 112, 3))
                preds = sf_model.predict(X, verbose=0)
                pred_idx = preds.argmax(axis=1)[0]
                raw_sf_action = sf_classes[pred_idx]
                
                # Debouncing Logic
                if raw_sf_action.lower() != "normal":
                    action_history.append(raw_sf_action)
                    # keep last 8 batches
                    if len(action_history) > 8:
                        action_history.pop(0)
                        
                    action_counts = {}
                    for act in action_history:
                        action_counts[act] = action_counts.get(act, 0) + 1
                    
                    confirmed_act = None
                    warning_act = None
                    for act, count in action_counts.items():
                        if count >= CONFIRMATION_THRESHOLD:
                            confirmed_act = act
                        elif count >= WARNING_THRESHOLD:
                            warning_act = act
                            
                    if confirmed_act:
                        is_target = True
                        count_of_threats[confirmed_act.upper()] = count_of_threats.get(confirmed_act.upper(), 0) + 1
                        draw_alert(frame, f"CONFIRMED ALERT: {confirmed_act.upper()}", y_alert_offset)
                        y_alert_offset += 40
                    elif warning_act:
                        draw_alert(frame, f"WARNING: {warning_act.upper()} DETECTED", y_alert_offset, color=(0, 165, 255)) # Orange
                        y_alert_offset += 40
                    else:
                        draw_alert(frame, f"ANALYZING: {raw_sf_action}...", y_alert_offset, color=(0, 255, 255)) # Yellow
                        y_alert_offset += 40
                else:
                    action_history.clear() # Reset memory if motion normalizes

        # ==========================================
        # 2. FIRE DETECTION
        # ==========================================
        if use_fire and model_fire is not None:
            res_fire = model_fire(frame)
            df = res_fire.pandas().xyxy[0]
            df = df[df['confidence'] >= args["confidence"]]
            if not df.empty:
                consecutive_detections["FIRE"] += 1
                if consecutive_detections["FIRE"] >= BOX_DETECTION_THRESHOLD:
                    is_target = True
                    count_of_threats["FIRE"] = count_of_threats.get("FIRE", 0) + 1
                    draw_alert(frame, "WARNING: FIRE DETECTED!", y_alert_offset, color=(0, 165, 255)) # Orange
                    y_alert_offset += 40
                    for _, row in df.iterrows():
                        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 3)
            else:
                consecutive_detections["FIRE"] = 0

        # ==========================================
        # 3. WEAPON DETECTION
        # ==========================================
        if use_weapon and model_weapon is not None:
            res_weapon = model_weapon(frame)
            df = res_weapon.pandas().xyxy[0]
            df = df[df['confidence'] >= args["confidence"]]
            if not df.empty:
                consecutive_detections["WEAPON"] += 1
                if consecutive_detections["WEAPON"] >= BOX_DETECTION_THRESHOLD:
                    is_target = True
                    count_of_threats["WEAPON"] = count_of_threats.get("WEAPON", 0) + 1
                    draw_alert(frame, "WARNING: WEAPON DETECTED!", y_alert_offset, color=(255, 0, 0)) # Blue
                    y_alert_offset += 40
                    for _, row in df.iterrows():
                        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)
            else:
                consecutive_detections["WEAPON"] = 0

        # ==========================================
        # 4. ACCIDENT DETECTION
        # ==========================================
        if use_accident and model_accident is not None:
            res_acc = model_accident(frame)
            df = res_acc.pandas().xyxy[0]
            df = df[df['confidence'] >= args["confidence"]]
            if not df.empty:
                consecutive_detections["ACCIDENT"] += 1
                if consecutive_detections["ACCIDENT"] >= BOX_DETECTION_THRESHOLD:
                    is_target = True
                    count_of_threats["ACCIDENT"] = count_of_threats.get("ACCIDENT", 0) + 1
                    draw_alert(frame, "WARNING: CAR ACCIDENT!", y_alert_offset, color=(255, 0, 255)) # Purple
                    y_alert_offset += 40
                    for _, row in df.iterrows():
                        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            else:
                consecutive_detections["ACCIDENT"] = 0

        # ==========================================
        # 5. GENERIC QUERY SEARCH
        # ==========================================
        if query_lower and 'model_generic' in globals():
            res_gen = model_generic(frame, conf=args["confidence"], verbose=False)
            for r in res_gen:
                for box in r.boxes:
                    cls_id = int(box.cls)
                    text_label = LABELS_GENERIC[cls_id]
                    if text_label.lower() in query_lower:
                        is_target = True
                        count_of_threats[text_label.upper()] = count_of_threats.get(text_label.upper(), 0) + 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        color = [int(c) for c in COLORS_GENERIC[cls_id]]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, text_label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        draw_alert(frame, f"TARGET FOUND: {text_label.upper()}", y_alert_offset, color=(0, 255, 0)) # Green
                        y_alert_offset += 40

        # ==========================================
        # METRICS: FPS & LATENCY
        # ==========================================
        loop_end_time = time.time()
        latency_ms = (loop_end_time - loop_start_time) * 1000
        fps = 1.0 / (loop_end_time - loop_start_time + 1e-5)
        cv2.putText(frame, f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # ==========================================
        # SUMMARIZATION LOGGER
        # ==========================================
        if is_target:
            if prev_frame is not None:
                diff = np.sum(np.absolute(frame - prev_frame)) / np.size(frame)
                if diff > threshold:
                    writer.write(frame)
                    prev_frame = frame.copy()
                    a += 1
                    cv2.imwrite(f'static/unique/unique{a}.jpg', frame)
                    print(f"💾 Captured Unique Alert Frame {a}")
                else:
                    prev_frame = frame.copy()
                    b += 1
                    cv2.imwrite(f'static/common/common{b}.jpg', frame)

        # Output Feed Stream (Optional for Video)
        # cv2.imshow("Video Processing Dashboard", frame)
    
    print("\n=== Video Recognition Results ===")
    print("Unique alert frames saved: ", a)
    print("Total frames processed: ", a + b)
    
    real_suspicious = "Unidentified"
    if count_of_threats:
        real_suspicious = max(count_of_threats, key=count_of_threats.get)
    print(f"Real Suspicious Activity: {real_suspicious} | Breakdown: {count_of_threats}")
    
    writer.release()
    print("[INFO] Cleaning up Video Engine...")
    vs.release()
    cv2.destroyAllWindows()
    
    return real_suspicious