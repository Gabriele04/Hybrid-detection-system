import json

import cv2
import numpy as np
import torch

'''
Second stage of the hybrid detection system: 
    MLLM-based analysis of detected events.
'''


class SecondStage:
    def __init__(
            self,
            model_id,
            load_in_8bit=False,
            max_dim=512
    ):
        self.model_id = model_id
        self.max_dim = max_dim
        self.load_in_8bit = load_in_8bit
        self.model = None
        self.processor = None

        print(f"Loading model '{model_id}' (8-bit: {load_in_8bit}, max_dim: {max_dim})...")
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

        min_pixels = 128 * 28 * 28
        max_pixels = max_dim * max_dim
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            use_fast=False,
            local_files_only=False
        )

        # Balance vram
        if load_in_8bit:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                attn_implementation="sdpa",
                device_map="auto",
                local_files_only=False
            )
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
                device_map="auto",
                local_files_only=False
            )

        # remove sampling parameter for no waring with do_sample=False
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None

        print("MLLM loaded with success.")

    def _calculate_spatial_position(self, box, img_w, img_h):
        # posizion of the founded box
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0

        if cx < img_w * 0.35:
            h_pos = "sul lato sinistro"
        elif cx > img_w * 0.65:
            h_pos = "sul lato destro"
        else:
            h_pos = "al centro"

        if cy < img_h * 0.35:
            v_pos = "in alto"
        elif cy > img_h * 0.65:
            v_pos = "in basso"
        else:
            v_pos = "nella zona centrale"

        return f"{v_pos}, {h_pos}"

    def analyze_event(self, clip_frames, target_box, event_type, num_keyframes=8, trigger_idx=None,
                      fps=25):
        if not clip_frames:
            return "Nessun frame disponibile per l'analisi."

        # 1. estrazione keyframe
        num_frames = len(clip_frames)
        trigger_keyframe_idx = None

        if num_frames <= num_keyframes:
            selected_frames = clip_frames
            if trigger_idx is not None and 0 <= trigger_idx < num_frames:
                trigger_keyframe_idx = trigger_idx
        else:
            indices = np.linspace(0, num_frames - 1, num_keyframes, dtype=int)
            if trigger_idx is not None and 0 <= trigger_idx < num_frames:
                # sostituzione keyframe della griglia più vicino con il frame esatto del trigger
                closest_pos = int(np.argmin(np.abs(indices - trigger_idx)))
                indices[closest_pos] = trigger_idx
                trigger_keyframe_idx = closest_pos
            selected_frames = [clip_frames[idx] for idx in indices]

        # fallback in case trigger_idx è none
        if trigger_keyframe_idx is None:
            trigger_keyframe_idx = len(selected_frames) // 2

        orig_h, orig_w = selected_frames[0].shape[:2]
        spatial_pos_str = self._calculate_spatial_position(target_box, orig_w, orig_h)

        # draw box on all keyframes only for static events
        # per soggetti in movimento (corsa, caduta, armi) la disegna  sul frame del trigger
        is_stationary_event = any(k in event_type for k in ["Borsa", "Oggetto", "Sovraffollamento"])

        # 2. visual grounding: disegna box sui keyframe e ridimensiona
        processed_frames = []
        for idx, f in enumerate(selected_frames):
            f_annotated = f.copy()

            if is_stationary_event or idx == trigger_keyframe_idx:
                x1, y1, x2, y2 = [int(v) for v in target_box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(orig_w, x2), min(orig_h, y2)

                cv2.rectangle(f_annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label_y = y1 - 8 if y1 > 20 else y1 + 20
                cv2.putText(f_annotated, "TARGET", (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            scale = self.max_dim / float(max(orig_h, orig_w)) if max(orig_h, orig_w) > self.max_dim else 1.0
            if scale < 1.0:
                f_resized = cv2.resize(f_annotated, (int(orig_w * scale), int(orig_h * scale)),
                                       interpolation=cv2.INTER_AREA)
            else:
                f_resized = f_annotated

            f_rgb = cv2.cvtColor(f_resized, cv2.COLOR_BGR2RGB)
            processed_frames.append(f_rgb)

        # 3. prompt
        safe_fps = float(fps) if fps and fps > 0 else 25.0
        clip_duration = max(len(clip_frames) / safe_fps, 0.1)
        effective_fps = len(processed_frames) / clip_duration
        num_frames = len(processed_frames)
        frame_interval = clip_duration / max(num_frames - 1, 1)

        box_desc = (
            f"The region of interest is highlighted across all frames by a red bounding box labeled 'TARGET' located {spatial_pos_str}."
            if is_stationary_event
            else f"The subject of interest is highlighted ONLY in the trigger frame (frame {trigger_keyframe_idx + 1} of {num_frames}) "
                 f"by a red bounding box labeled 'TARGET' located {spatial_pos_str}; track that exact subject across all frames before and after."
        )

        prompt_text = (
            f"You are an expert hospital video surveillance analyst.\n"
            f"An automated detector triggered a preliminary alert for: '{event_type}'.\n"
            f"The attached video consists of {num_frames} keyframes in strict chronological order "
            f"(showing before, during, and after the trigger), spanning a total duration of {clip_duration:.1f} seconds "
            f"(approximately {frame_interval:.2f} seconds between consecutive frames).\n"
            f"{box_desc}\n\n"
            f"ZERO-TOLERANCE SECURITY RULES (HIGHEST PRIORITY):\n"
            f"- WEAPONS & BLUNT OBJECTS: Anyone carrying a weapon or potential blunt weapon inside a hospital "
            f"(e.g., baseball bat, club, crowbar, knife, firearm) is ALWAYS a REAL ANOMALY, "
            f"REGARDLESS of whether the person appears calm, passive, or is simply walking/standing. "
            f"Do NOT classify a real weapon or baseball bat as a false alarm just because there is no active violence.\n"
            f"- Only classify a weapon alert as a FALSE ALARM if the object is clearly misidentified "
            f"(e.g., it is actually a crutch, umbrella, walking cane, or medical scissors held by uniformed staff).\n\n"
            f"HOSPITAL CONTEXT RULES (FOR NON-WEAPON ALERTS):\n"
            f"- RUNNING / FAST MOVEMENT: Use the total duration ({clip_duration:.1f}s) and the distance covered between frames "
            f"to judge speed. Someone covering a large distance rapidly with a running stride is RUNNING (REAL ANOMALY if it indicates "
            f"panic, flight, or an urgent emergency); normal or brisk walking is a FALSE ALARM.\n"
            f"- OVERCROWDING: Waiting rooms with many people calmly seated, orderly queues at reception, "
            f"or medical staff walking briskly are NORMAL. Overcrowding is a REAL ANOMALY only if people are "
            f"chaotically gathered, blocking corridors/exits, or showing agitation/panic.\n"
            f"- FALLS / FAINTING: Check the later frames. If the person simply bends down and stands back up, "
            f"it is a FALSE ALARM; if they remain on the ground or appear distressed, it is a REAL ANOMALY.\n"
            f"- ABANDONED BAGS: REAL ANOMALY only if the bag is truly unattended and isolated, not held, worn, or next to its seated owner.\n"
            f"- ANIMALS: Unattended animals or pets inside clinical areas are a REAL ANOMALY; only clearly identifiable service dogs on a leash may be NORMAL.\n\n"
            f"OUTPUT GUIDELINES:\n"
            f"1. Write your entire response in natural, professional ITALIAN.\n"
            f"2. Rely strictly on what is visually evident in the frames. Describe the temporal evolution clearly, "
            f"identifying subjects by clothing, color, role, or action (e.g., 'l'operatore sanitario in divisa blu', 'l'uomo con la felpa scura').\n"
            f"3. NEVER use numeric IDs (e.g., 'ID 5', 'track 12') or generic labels like 'persona 1', 'persona 2'.\n\n"
            f"Format your final response EXACTLY as follows:\n"
            f"DESCRIZIONE: [Descrizione fluida in italiano di cosa accade nei frame e nell'area evidenziata]\n"
            f"ESITO: [Anomalia Reale oppure Falso Allarme]\n"
            f"MOTIVAZIONE: [Breve motivazione clinico-operativa della decisione finale]"
        )

        messages = [
            {"role": "user", "content": [
                {"type": "video", "video": processed_frames, "fps": effective_fps},
                {"type": "text", "text": prompt_text}
            ]}
        ]

        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            inputs = self.processor(
                text=[text_prompt],
                videos=[processed_frames],
                fps=effective_fps,
                padding=True,
                return_tensors="pt"
            ).to(self.model.device)
        except TypeError:
            inputs = self.processor(
                text=[text_prompt],
                videos=[processed_frames],
                padding=True,
                return_tensors="pt"
            ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False
            )

        generated_ids = [output_ids[i][len(inputs.input_ids[i]):] for i in range(len(output_ids))]
        response = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        torch.cuda.empty_cache()
        return response

    def analyze_general_event(
            self,
            window_frames,
            # people_count=0,
            num_keyframes=4,
            window_sec=10
    ):
        """
        analizza N frame cronologici distribuiti su window_sec secondi per rilevare
        anomalie generali/ambientali non coperte dalle regole YOLO.
        """
        if not window_frames:
            return {"anomalia_rilevata": False}

        num_frames = len(window_frames)
        if num_frames <= num_keyframes:
            selected_frames = window_frames
        else:
            indices = np.linspace(0, num_frames - 1, num_keyframes, dtype=int)
            selected_frames = [window_frames[idx] for idx in indices]

        orig_h, orig_w = selected_frames[0].shape[:2]
        processed_frames = []
        for f in selected_frames:
            scale = self.max_dim / float(max(orig_h, orig_w)) if max(orig_h, orig_w) > self.max_dim else 1.0
            f_resized = (
                cv2.resize(f, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
                if scale < 1.0 else f
            )
            processed_frames.append(cv2.cvtColor(f_resized, cv2.COLOR_BGR2RGB))

        # non da risultati promettenti
        # context_hint = (
        #     "La scena risulta priva di persone: concentrati esclusivamente su anomalie ambientali o strutturali."
        #     if people_count == 0
        #     else f"Sono presenti circa {people_count} persone: IGNORA azioni ordinarie (camminare, correre, cadere, sedersi, alzarsi) già gestite dal modulo primario."
        # )

        prompt_text = (
            f"You are an AI hospital safety monitor analyzing {num_keyframes} chronological surveillance frames (~{window_sec} seconds).\n"
            # f"Context: {context_hint}\n\n"
            "Detect ONLY general, environmental, or atypical safety anomalies:\n"
            "- Fire, smoke, sparks, or electrical hazards\n"
            "- Water leaks, blood, or hazardous liquid spills on the floor\n"
            "- Overturned medical equipment, wheelchairs, or stretchers blocking exits/corridors\n"
            "- Physical altercations, vandalism, or aggressive behavior\n"
            "- Unauthorized intrusion in restricted zones or doors forced open\n"
            "- Animals, weapons, or dangerous objects in a hospital context\n"
            "- Overcrowding or panic situations\n"
            "- General anomalies not covered by the above categories\n\n"
            "Respond ONLY with a valid JSON object (no markdown):\n"
            "{\n"
            '  "anomalia_rilevata": true or false,\n'
            '  "categoria": "none" | "incendio_fumo" | "liquidi_ostacoli" | "aggressione_vandalismo" | "intrusione" | "altro",\n'
            '  "gravita": "nessuna" | "bassa" | "media" | "alta",\n'
            '  "confidenza": 0.0,\n'
            f'  "descrizione": "Breve spiegazione in italiano di cosa accade nei {num_keyframes} frame."\n'
            "}"
        )

        effective_fps = len(processed_frames) / max(float(window_sec), 0.1)
        messages = [
            {"role": "user", "content": [
                {"type": "video", "video": processed_frames, "fps": effective_fps},
                {"type": "text", "text": prompt_text}
            ]}
        ]

        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            inputs = self.processor(
                text=[text_prompt],
                videos=[processed_frames],
                fps=effective_fps,
                padding=True,
                return_tensors="pt"
            ).to(self.model.device)
        except TypeError:
            inputs = self.processor(
                text=[text_prompt],
                videos=[processed_frames],
                padding=True,
                return_tensors="pt"
            ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)

        generated_ids = [output_ids[i][len(inputs.input_ids[i]):] for i in range(len(output_ids))]
        raw_response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        torch.cuda.empty_cache()

        clean_json = raw_response.replace("```json", "").replace("```", "").strip()
        start_idx, end_idx = clean_json.find("{"), clean_json.rfind("}")
        if start_idx != -1 and end_idx != -1:
            clean_json = clean_json[start_idx:end_idx + 1]
        try:
            parsed = json.loads(clean_json)
            return parsed if isinstance(parsed, dict) else {"anomalia_rilevata": False, "raw_error": raw_response}
        except json.JSONDecodeError:
            return {"anomalia_rilevata": False, "raw_error": raw_response}

