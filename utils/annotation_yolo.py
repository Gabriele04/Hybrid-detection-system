from pathlib import Path
import cv2
import imageio.v2 as imageio
from ultralytics import YOLO

'''
Annotazione video con YOLO della cartella resources e salvataggio nella cartella annotated
'''

model = YOLO("../yolo26x.pt")

target_classes = [0, 16, 24, 26, 28, 34, 76]

# mappa dei colori in formato BGR per classe
custom_colors = {
    0: (0, 255, 0),      # person -> Verde
    16: (255, 165, 0),   # dog -> Azzurro/Blu
    24: (0, 255, 255),   # backpack -> Giallo
    26: (255, 0, 255),   # handbag -> Magenta
    28: (255, 255, 0),   # suitcase -> Ciano
    34: (0, 128, 255),   # baseball bat -> Arancione
    76: (0, 0, 255)      # scissors -> Rosso
}

input_dir = Path("../resources")
output_dir = Path("../annotated")
output_dir.mkdir(parents=True, exist_ok=True)  # Crea la cartella 'annotated' se non esiste

video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
video_files = sorted([
    f for f in input_dir.iterdir()
    if f.is_file() and f.suffix.lower() in video_extensions
])

print(f"Trovati {len(video_files)} video in '{input_dir}'. Inizio elaborazione...")

for idx, input_path in enumerate(video_files, start=1):
    # mantiene lo stesso nome del file di input dentro la cartella 'annotated'
    output_path = output_dir / f"{input_path.stem}.mp4"
    print(f"[{idx}/{len(video_files)}] Elaborazione: {input_path.name} -> {output_path}")

    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.release()

    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1
    )

    results = model.predict(
        source=str(input_path),
        classes=target_classes,
        stream=True,
        save=False,
        verbose=False
    )

    for frame_result in results:
        frame = frame_result.orig_img.copy()

        for box in frame_result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            label = f"{model.names[cls_id]} {conf:.2f}"
            color = custom_colors.get(cls_id, (255, 255, 255))

            # bordo
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=1)

            # etichetta
            font_scale = 0.45
            font_thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

            cv2.rectangle(frame, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                font_thickness,
                cv2.LINE_AA
            )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        writer.append_data(frame_rgb)

    writer.close()
    print(f"Salvato: {output_path}")

print("\nElaborazione completata per tutti i video.")