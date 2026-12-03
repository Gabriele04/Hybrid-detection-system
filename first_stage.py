import json
import math
from collections import deque, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from second_stage import SecondStage

'''
First stage of the hybrid detection system: 
    1. YOLO-based object detection and tracking,
    2. heuristic analysis
    3. triggering of the second stage (MLLM)
'''

'''
Configuration parameters
'''
# -----------------------------------------------------
YOLO_PAST_SEC = 2                                       # secondi PRIMA del trigger YOLO
YOLO_LOOKAHEAD_SEC = 1                                  # secondi DOPO il trigger YOLO
YOLO_WINDOW_SEC = YOLO_PAST_SEC + YOLO_LOOKAHEAD_SEC    # durata totale clip
YOLO_KEYFRAMES = 8                                      # numero di frame estratti dalla clip YOLO da mandare a Qwen

GENERAL_WINDOW_SEC = 8       # intervallo e durata finestra per il detector generale
GENERAL_KEYFRAMES = 4        # numero di frame estratti per il detecrot generale da mandare a Qwen
# ----------------------------------------------------
class FirstStage:
    def __init__(self, yolo, video_path=None, output_json_path=None, mllm=None):
        self.video_path = video_path
        self.output_json = output_json_path
        self.yolo = yolo

        self.mllm = mllm if mllm is not None else SecondStage()

        # temporal buffer 100 di defualt, dopo viene aggiornato in process_video() in base a fps e finestra temporale
        self.frame_buffer = deque(maxlen=100)

        # stationary object tracking (borse/valigie/zaini)
        # structure: key -> {'first_frame': int, 'last_frame': int, 'center': (x,y), 'box': list, 'cls': str, 'frames_seen': int}
        self.stationary_bags = {}
        self._bag_seq = 0
        # history of people's positions for run calculation
        self.person_history = defaultdict(lambda: deque(maxlen=96))
        self.anomalies_detected = []
        # cooldown to prevent repeated calls on the same thing
        self.active_alerts = {}

    def _has_scene_changed(self, frame_a, frame_b, threshold=2.5):
        #controllo veloce per evitare chiamate al secondo stadio su scene immobili.
        small_a = cv2.resize(frame_a, (160, 90))
        small_b = cv2.resize(frame_b, (160, 90))
        diff = cv2.absdiff(small_a, small_b)
        return float(np.mean(diff)) > threshold

    def calculate_distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def _box_overlap_ratio(self, boxA, boxB):
        # calculate the percentage of the area of box A covered by box B
        ix1 = max(boxA[0], boxB[0])
        iy1 = max(boxA[1], boxB[1])
        ix2 = min(boxA[2], boxB[2])
        iy2 = min(boxA[3], boxB[3])

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter_area = (ix2 - ix1) * (iy2 - iy1)
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        return inter_area / areaA if areaA > 0 else 0.0

    def check_heuristics(self, frame_num, boxes, track_ids, classes, confs, frame_w, frame_h, fps=25):
        """
        logical rules for triggering MLLM:
        1. fainting/falling (person on the ground)
        2. sudden running
        3. unattended objects / abandoned bags
        4. animals
        5. weapons or dangerous objects
        6. overcrowding
        """
        triggers = []
        people_boxes = []
        people_centers = []
        detected_bags = []

        # fattori di scala rispetto alla risoluzione di riferimento 1280x720
        scale_x = frame_w / 1280.0
        scale_y = frame_h / 720.0
        scale = ((frame_w ** 2 + frame_h ** 2) ** 0.5) / ((1280.0 ** 2 + 720.0 ** 2) ** 0.5)

        animal_classes = {"dog", "cat", "bird", "horse", "cow", "bear", "sheep"}
        weapon_classes = {"knife", "baseball bat", "scissors"}

        # separation of identified categories
        for box, track_id, cls, conf in zip(boxes, track_ids, classes, confs):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            center = (x1 + w / 2, y1 + h / 2)
            class_name = self.yolo.names[int(cls)]

            if class_name == "person":
                people_boxes.append(box)
                people_centers.append(center)

                margin_x = int(frame_w * 0.03)  # 3% tolerancedal from side border
                margin_y = int(frame_h * 0.03)
                is_touching_edge = (x1 <= margin_x) or (x2 >= frame_w - margin_x) or (y2 >= frame_h - margin_y)
                # 1. FAINTING/FALLING (person on the ground with a horizontal proportion)
                if h > 0 and (w / h) > 1.4 and w > (100 * scale_x):
                    if not is_touching_edge:
                        triggers.append({
                            # unique id for tracked person or pseudo-id for untracked person based on position on a 100x100 pixel box
                            "id": f"person_{track_id}" if track_id > 0 else f"person_untracked_{int(center[0]//100)}_{int(center[1]//100)}",
                            "type": "Possibile Svenimento o Caduta a Terra",
                            "box": box
                        })

                # 2. RUNNING (rapid shift in time)
                if track_id > 0:
                    self.person_history[track_id].append((frame_num, center))
                    hist = self.person_history[track_id]
                    target_delta = max(1, int(fps * 0.5))
                    if len(hist) >= 2 and (hist[-1][0] - hist[0][0]) >= target_delta:
                        old_f, old_c = hist[0]
                        for f_idx, c_pos in reversed(hist):
                            if frame_num - f_idx >= target_delta:
                                old_f, old_c = f_idx, c_pos
                                break
                        dt_sec = (frame_num - old_f) / float(fps)
                        if 0.2 <= dt_sec <= 1.5:
                            speed_px_sec = self.calculate_distance(center, old_c) / dt_sec
                            if speed_px_sec > (360 * scale):  # equivalente a 180px in 0.5s
                                triggers.append({
                                    "id": f"person_{track_id}",
                                    "type": "Persona che corre",
                                    "box": box
                                })

            elif class_name in ["handbag", "backpack", "suitcase"]:
                detected_bags.append((box, center, class_name, conf))

            elif class_name in animal_classes:
                triggers.append({
                    "id": f"animal_{track_id}" if track_id > 0 else f"animal_untracked_{int(center[0]//100)}_{int(center[1]//100)}",
                    "type": f"Presenza di Animale ({class_name})",
                    "box": box
                })

            elif class_name in weapon_classes:
                triggers.append({
                    "id": f"weapon_{track_id}" if track_id > 0 else f"weapon_untracked_{int(center[0]//100)}_{int(center[1]//100)}",
                    "type": f"Possibile Arma o Oggetto Pericoloso ({class_name})",
                    "box": box
                })

        # 3. MANAGEMENT OF ABANDONED BAGS AND OBJECTS
        # and updating the spatial status of objects
        matched_keys = set()
        for bag_box, center, class_name, conf in detected_bags:
            # searching for a match within n-pixel radius
            best_key = None
            min_dist = float("inf")
            for k, obj in self.stationary_bags.items():
                d = self.calculate_distance(center, obj["center"])
                if d < (45 * scale) and d < min_dist:
                    min_dist = d
                    best_key = k

            if best_key is not None:
                self.stationary_bags[best_key]["last_frame"] = frame_num
                self.stationary_bags[best_key]["frames_seen"] += 1
                self.stationary_bags[best_key]["center"] = center
                self.stationary_bags[best_key]["box"] = bag_box
                matched_keys.add(best_key)
            else:
                self._bag_seq += 1
                new_key = f"bag_{self._bag_seq}"
                self.stationary_bags[new_key] = {
                    "first_frame": frame_num,
                    "last_frame": frame_num,
                    "center": center,
                    "box": bag_box,
                    "cls": class_name,
                    "frames_seen": 1
                }
                matched_keys.add(new_key)

        # cleaning up objects that have not been detected for over 1 seconds
        for k in list(self.stationary_bags.keys()):
            if frame_num - self.stationary_bags[k]["last_frame"] > fps * 1:
                del self.stationary_bags[k]

        # verification of abandonment conditions for each stationary object
        for k, obj in self.stationary_bags.items():
            duration_seen = frame_num - obj["first_frame"]
            # stationary state must be maintained for at least n second and that the object was seen in x frames (10) => is not allucinating.
            if duration_seen >= int(fps * 5.0) and obj["frames_seen"] >= 10:
                bag_box = obj["box"]
                bag_center = obj["center"]

                # check whether someone is sitting in contact with the bag => not abandoned
                is_contact_with_person = False
                for p_box in people_boxes:
                    # se più del 40% della borsa si sovrappone a una persona, è indossata/tenuta
                    if self._box_overlap_ratio(bag_box, p_box) > 0.40:
                        is_contact_with_person = True
                        break

                if not is_contact_with_person:
                    # minimum distance from any person
                    min_person_dist = min(
                        [self.calculate_distance(bag_center, pc) for pc in people_centers] + [float("inf")]
                    )
                    # if there is no contact and the nearest person is at least n pixels away
                    if min_person_dist > (110 * scale):
                        triggers.append({
                            "id": k,
                            "type": "Oggetto o Borsa Abbandonata / Incustodita",
                            "box": bag_box
                        })

        # 4. CRITICAL OVERCROWDING
        if len(people_centers) > 15:
            margin_x = int(frame_w * 0.03)  # tolerance border
            margin_y = int(frame_h * 0.03)
            triggers.append({
                "id": "sovraffollamento_globale",
                "type": f"Sovraffollamento Critico (individuate {len(people_centers)} persone)",
                "box": [0, 0, frame_w - margin_x, frame_h - margin_y],
            })

        return triggers

    def process_video(self, cap=None):
        if not self.video_path or not Path(self.video_path).exists():
            print(f"Errore: video non trovato in {self.video_path}")
            return

        if cap is None:
            cap = cv2.VideoCapture(str(self.video_path))

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = round(raw_fps) if raw_fps and raw_fps > 0 else 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_num = 0

        print(f"Inizio analisi video: {self.video_path} ({total_frames} frame, {fps} fps)")

        max_buffer_sec = max(YOLO_WINDOW_SEC, GENERAL_WINDOW_SEC)
        self.frame_buffer = deque(maxlen=int(fps * max_buffer_sec))
        self.stationary_bags.clear()
        self._bag_seq = 0
        self.person_history.clear()
        self.anomalies_detected.clear()
        self.active_alerts.clear()

        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        lookahead_frames = int(fps * YOLO_LOOKAHEAD_SEC)
        yolo_clip_len = int(fps * YOLO_WINDOW_SEC)
        general_check_interval = int(fps * GENERAL_WINDOW_SEC)
        min_general_frames = GENERAL_KEYFRAMES

        last_general_frame = None
        #last_yolo_mllm_frame = -general_check_interval

        yolo_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        pending_alerts = []
        self.yolo.predictor = None
        try:
            print(f"[DEBUG] fps={fps}, total_frames={total_frames}, interval={general_check_interval}, min_frames={min_general_frames}, buf_maxlen={self.frame_buffer.maxlen}")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1
                self.frame_buffer.append(frame)
                #people_count = 0

                if frame_num % int(fps * 30) == 0:
                    stale_ids = [
                        tid for tid, hist in self.person_history.items()
                        if not hist or (frame_num - hist[-1][0]) > int(fps * 30)
                    ]
                    for tid in stale_ids:
                        del self.person_history[tid]

                # YOLO tracking with permissive confidence (0.15, default:0.1) to found even bag and persons in difficult conditions
                results = self.yolo.track(frame, persist=True, verbose=False, conf=0.15, tracker="bytetrack.yaml", device=yolo_device)
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:

                    boxes = results[0].boxes.xyxy.cpu().tolist()
                    track_ids = (
                        results[0].boxes.id.int().cpu().tolist()
                        if results[0].boxes.id is not None
                        else [-1] * len(boxes)
                    )
                    classes = results[0].boxes.cls.int().cpu().tolist()
                    confs = results[0].boxes.conf.cpu().tolist()
                    #people_count = sum(1 for c in classes if self.yolo.names[int(c)] == "person")
                    # check heuristicks
                    triggers = self.check_heuristics(frame_num, boxes, track_ids, classes, confs, frame_w, frame_h, fps=fps)

                    # processes up to 2 distinct alarms per frame so as not to block the pipeline
                    for trigger in triggers[:2]:
                        alert_id = trigger["id"]
                        event_type = trigger["type"]
                        base_type = event_type.split(" (")[0] if "Sovraffollamento Critico" in event_type else event_type
                        # because in case event type is crowding it adds the number of people and this is gonna differentiate
                        # two sussequential event => two calls to the mllm
                        alert_key = (alert_id, base_type)

                        # cooldown of n seconds for the same event
                        if alert_key in self.active_alerts and (frame_num - self.active_alerts[alert_key]) < (fps * 5):
                            continue

                        self.active_alerts[alert_key] = frame_num
                        pending_alerts.append({
                            "trigger_frame": frame_num,
                            "execute_frame": frame_num + lookahead_frames,
                            "event_type": event_type,
                            "target_box": trigger["box"]
                        })

                ready_alerts = [a for a in pending_alerts if frame_num >= a["execute_frame"]]
                pending_alerts = [a for a in pending_alerts if frame_num < a["execute_frame"]]

                for alert in ready_alerts:
                    print(
                        f"\n[{alert['trigger_frame']} -> {frame_num}/{total_frames}] Analisi MLLM con contesto Passato+Futuro: '{alert['event_type']}'...")

                    clip = list(self.frame_buffer)[-yolo_clip_len:]
                    trigger_idx = max(0, len(clip) - 1 - (frame_num - alert["trigger_frame"])) # index of the frame in the clip corresponding to the trigger frame
                    # MLLM invocation
                    mllm_output = self.mllm.analyze_event(clip, alert["target_box"], alert["event_type"], num_keyframes=YOLO_KEYFRAMES, trigger_idx=trigger_idx, fps=fps)
                    print(f"--- Rapporto MLLM ---\n{mllm_output}\n------------------------")

                    last_yolo_mllm_frame = frame_num
                    self.anomalies_detected.append({
                        "start_frame": max(0, frame_num - len(clip)),
                        "trigger_frame": alert["trigger_frame"],
                        "end_frame": frame_num,
                        "event_type": alert["event_type"],
                        "is_real_anomaly": "anomalia reale" in mllm_output.lower(),
                        "mllm_output": mllm_output,
                        "target_box": alert["target_box"]
                    })
                    # 3. detector periodico per anomalie generali non coperte da YOLO
                if frame_num % general_check_interval == 0 and len(self.frame_buffer) >= min_general_frames:
                    # evita doppioni se YOLO+MLLM ha appena analizzato la scena negli ultimi yolo_clip_len secondi
                    # recently_analyzed = (frame_num - last_yolo_mllm_frame) < yolo_clip_len #Tolto qui e anche nell'if, in modo da analizzare comunque anche se YOLO ha triggerato da poco
                    scene_changed = (last_general_frame is None) or self._has_scene_changed(last_general_frame, frame)
                    print(f"[DEBUG ANOMALIA GENERALE] Triggerata al frame {frame_num}! scene_changed={scene_changed}")
                    #if not recently_analyzed and scene_changed:
                    if scene_changed:
                        last_general_frame = frame.copy()
                        window_clip = list(self.frame_buffer)[-general_check_interval:]
                        # res = self.mllm.analyze_general_event(window_clip, people_count=people_count, num_keyframes=GENERAL_KEYFRAMES, window_sec=GENERAL_WINDOW_SEC)
                        res = self.mllm.analyze_general_event(window_clip, num_keyframes=GENERAL_KEYFRAMES, window_sec=GENERAL_WINDOW_SEC)
                        print(f"[DEBUG ANOMALIA GENERALE] Risposta MLLM: {res}")

                        try:
                            conf_val = float(res.get("confidenza") or 0.0)
                        except (TypeError, ValueError):
                            conf_val = 0.0

                        if res.get("anomalia_rilevata") and conf_val >= 0.65:
                            cat = res.get("categoria", "non specificata")
                            grav = res.get("gravita", "non specificata")
                            desc = res.get("descrizione", "")
                            print(
                                f"\n[Anomalia generale @ frame {frame_num}] Rilevata anomalia ({cat} - {grav}): {desc}")

                            formatted_report = (
                                f"DESCRIZIONE: {desc}\n"
                                f"ESITO: Anomalia Reale (Gravità: {grav}, Confidenza: {res.get('confidenza')})\n"
                                f"MOTIVAZIONE: Rilevamento automatico sentinella ambientale ({cat})."
                            )
                            self.anomalies_detected.append({
                                "start_frame": max(0, frame_num - len(window_clip)),
                                "trigger_frame": frame_num,
                                "end_frame": frame_num,
                                "event_type": f"Anomalia Generale ({cat})",
                                "is_real_anomaly": True,
                                "mllm_output": formatted_report,
                                "target_box": [0, 0, frame_w, frame_h]
                            })
            for alert in pending_alerts:
                print(
                    f"\n[{alert['trigger_frame']} -> {frame_num}/{total_frames}] Analisi MLLM (residuo): '{alert['event_type']}'...")
                clip = list(self.frame_buffer)[-yolo_clip_len:]
                trigger_idx = max(0, len(clip) - 1 - (frame_num - alert["trigger_frame"])) # index of the frame in the clip corresponding to the trigger frame
                mllm_output = self.mllm.analyze_event(clip, alert["target_box"], alert["event_type"], num_keyframes=YOLO_KEYFRAMES, trigger_idx=trigger_idx, fps=fps)
                print(f"--- Rapporto MLLM ---\n{mllm_output}\n------------------------")
                self.anomalies_detected.append({
                    "start_frame": max(0, frame_num - len(clip)),
                    "trigger_frame": alert["trigger_frame"],
                    "end_frame": frame_num,
                    "event_type": alert["event_type"],
                    "is_real_anomaly": "anomalia reale" in mllm_output.lower(),
                    "mllm_output": mllm_output,
                    "target_box": alert["target_box"]
                })
        finally:
            cap.release()

        self.save_results(fps)

    def save_results(self, fps):
        output_data = {
            "video_filename": str(Path(self.video_path).name),
            "fps": fps,
            "anomalies": self.anomalies_detected
        }
        out_path = Path(self.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        print(f"Analisi completata. Dati salvati in: {self.output_json}")