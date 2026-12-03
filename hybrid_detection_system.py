import warnings
from pathlib import Path

from ultralytics import YOLO

from first_stage import FirstStage
from second_stage import SecondStage

# suppressing warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers.generation.configuration_utils")
warnings.filterwarnings("ignore", category=FutureWarning)



''' 
Main script for the hybrid detection system.
It processes all video files in the 'resources' folder and generates corresponding JSON outputs.
'''

'''
Models
'''
YOLO_MODEL = "yolo26x.pt"
# if you want to use a different MLLM, you have to change it here and in the init of second_stage.py
QWEN_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"




if __name__ == "__main__":
    input_folder = Path("resources")

    if not input_folder.exists() or not input_folder.is_dir():
        print(f"ERRORE: Cartella '{input_folder}' non trovata. Creala e inserisci dei video.")
    else:
        video_extensions = [".mp4", ".avi", ".mkv", ".mov"]
        video_files = [f for f in input_folder.iterdir() if f.suffix.lower() in video_extensions]

        if not video_files:
            print(f"Nessun video trovato nella cartella '{input_folder}'.")
        else:
            print(f"Trovati {len(video_files)} video. Inizializzazione pipeline...")

            # initialization of qwen
            mllm_engine = SecondStage(
                model_id=QWEN_MODEL,
                load_in_8bit=False,  # native fp16 on tensor cores
                max_dim=512
            )

            print(f"\nInizio elaborazione batch di {len(video_files)} video...\n")

            for idx, video_path in enumerate(video_files, 1):
                json_output = video_path.with_suffix(".json")

                # to reprocessing a specific file, delete its .json
                if json_output.exists():
                    print(f"[{idx}/{len(video_files)}] Salto '{video_path.name}': file JSON già esistente.")
                    continue

                print(f"[{idx}/{len(video_files)}] Elaborazione di: {video_path.name} ...")

                system = FirstStage(
                    video_path=str(video_path),
                    output_json_path=str(json_output),
                    mllm=mllm_engine,
                    yolo=YOLO(YOLO_MODEL)
                )
                system.process_video()

            print("\nElaborazione batch di tutti i video completata!")