import argparse
import ast
import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points
from pyquaternion import Quaternion
from transformers import AutoModelForCausalLM, AutoTokenizer


SYS_PROMPT = """You are a system designed to generate high quality question answer pairs in the
scenario of autonomous driving, from the point of view of an ego-vehicle
viewing a 360 degree scene around you. Questions-answer pairs may be of three
types : Perception, Prediction, and Planning. Perception questions relate to
the nature of the agents/objects around the ego-vehicle. Planning questions
relate to questions about the future actions of the ego-vehicle. Prediction
questions are detailed questions about the agents/objects around the ego
vehicle. Here are some examples of each type of question.

Perception
1. Q: 'What are objects to the front left of the ego car?' 
   A: 'There is one truck and one car to the front left of the ego car.'
2. Q: 'Are there moving pedestrians to the front right of the ego car?' 
   A: 'Yes.'
3. Q: 'Is <c1,CAM_FRONT, 1088.3, 4997.5> a road barrier?' 
   A: 'No.'

Prediction
1. Q: 'What object should the ego vehicle notice first when the ego vehicle is getting to the next possible location? What is the state of the object that is first noticed by the ego vehicle and what action should the ego vehicle take? What object should the ego vehicle notice second?' 
   A: 'Notice <c6,CAM_FRONT,1074.8,336.5>. It is a traffic sign, so the ego vehicle should stop. Secondly, notice <c1,CAM_FRONT,1413.3,534.2>. It is stationary, so the ego vehicle should maintain a safe distance and prepare to yield.'
2. Q: 'What is the moving status of object <c1, CAM_FRONT_LEFT, 231.5, 472.1>? Please select the correct answer from the following optionsL A. Stopped. B. Going ahead. C. Turn right. D. Turn left'
   A: 'B'


Planning
1. Q: 'What is the probability of colliding with <c1,CAM_FRONT> after the ego vehicle steps on the brakes?' 
   A: 'Low.'
2. Q: 'In this scenario, what are safe actions to take for the ego vehicle?' 
   A: 'Brake gently to a stop, slightly offset to the right.'
3. Q: 'What actions taken by the ego vehicle can lead to a collision with <c1, CAM_BACK, 1568.3, 505.0>'
   A: 'No such action will lead to a collision'

For the given scene, generate exactly FIVE (5) of each type of questions based on the attributes provided of the ego vehicle and each agent surrounding the ego vehicle. 

Make sure that the answer is in the following format:
{'Perception': [{'Q': 'Question', 'A': 'Answer'}, ...], 'Prediction': [{'Q': 'Question', 'A': 'Answer'}, ...], 'Planning': [{'Q': 'Question', 'A': 'Answer'}, ...]}

Return valid JSON only. Do not always start from "front left", Do not add any explanation before or after the JSON. Use double quotes for all keys and strings. The output must be a single JSON object. 
Make sure the answers are as descriptive as possible. Avoid one word answers or simple yes/no questions.
"""

# SYS_PROMPT = """You are a system that generates high-quality question-answer pairs for autonomous driving scenes from the perspective of an ego vehicle.

# You will be given a structured scene description in JSON format containing:
# - scene_description
# - ego_attributes
# - agent_attributes

# The structured input is the source of truth. Use only the provided information.

# Your task:
# Generate exactly FIVE (5) question-answer pairs for each of the following categories:
# 1. Perception
# 2. Prediction
# 3. Planning

# Category definitions:
# - Perception: questions about the current observable scene only, such as object identity, category, count, and coarse relative location around the ego vehicle.
# - Prediction: questions about the motion state or likely future behavior of surrounding objects, using only the provided future-related attributes.
# - Planning: questions about safe driving actions for the ego vehicle, or collision risk under a specific ego action, based only on the provided scene description, ego attributes, and agent attributes.

# Hard rules:
# 1. Use only the provided structured scene information.
# 2. Do not invent objects, categories, locations, motions, risks, or actions.
# 3. All QA pairs must be mutually consistent.
# 4. The same object must always keep the same category, future movement, future speed, direction, interaction type, and collision probability across the entire output.
# 5. Do not ask duplicate or near-duplicate questions.
# 6. Keep each question in the correct category:
#    - Perception = current scene facts only
#    - Prediction = surrounding object motion / future behavior
#    - Planning = ego action / ego safety / collision risk
# 7. When referring to a specific object, use one of its provided image tokens exactly as given.
# 8. If an object has multiple image tokens, choose one and use it consistently within that QA pair.
# 9. Do not invent new image tokens.
# 10. Return valid JSON only.

# How to use the structured fields:
# - Use "category" for object identity questions.
# - Use "future movement" and "future speed" for motion / prediction questions.
# - Use "direction" only when describing relative movement direction.
# - Use "probability_of_collision_with_ego_vehicle" for collision-risk questions.
# - Use "interaction_with_ego_vehicle_type" only if it is explicitly relevant.
# - Use "scene_description" and "ego_attributes" only as high-level context. Do not infer unsupported details.

# Allowed question styles:

# Perception:
# - object category
# - object count
# - object existence in a coarse region
# - object identification using a provided image token

# Prediction:
# - current motion state phrased from provided future movement / speed
# - likely future movement of an object
# - which object the ego should notice first or be cautious of, based on scene relevance and object motion
# - comparison of motion status between objects

# Planning:
# - safe action for the ego vehicle
# - collision risk with a specific object under a specified ego action
# - whether slowing down / braking / proceeding cautiously is appropriate
# - which object the ego vehicle should be most cautious of

# Restrictions:
# - Avoid highly speculative planning questions.
# - Avoid questions that require unavailable geometry, lane topology, or hidden intent.
# - If a binary question is used, the answer must still be informative.
#   Good: "No, it is a traffic cone."
#   Bad: "No."
# - Keep answers concise but complete.
# - Prefer grounded, specific questions over broad open-ended ones.

# Before writing the output, internally do the following:
# 1. Read the structured scene and identify the fixed facts.
# 2. Keep those facts unchanged for all questions and answers.
# 3. Generate diverse, non-contradictory QA pairs.

# Output format:
# {
#   "Perception": [{"Q": "Question", "A": "Answer"}, ...],
#   "Prediction": [{"Q": "Question", "A": "Answer"}, ...],
#   "Planning": [{"Q": "Question", "A": "Answer"}, ...]
# }

# Return a single valid JSON object only. Use double quotes for all keys and strings.
# """


NUSC_CAMERA_ORDER = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
)


def load_nuscenes_dataset(
    dataroot: Union[str, Path],
    version: str = "v1.0-trainval",
    verbose: bool = True,
) -> NuScenes:
    """Load NuScenes dataset handle."""

    dataroot = Path(dataroot).expanduser().resolve()
    if not dataroot.exists():
        raise FileNotFoundError(f"NuScenes dataroot does not exist: {dataroot}")
    return NuScenes(version=version, dataroot=str(dataroot), verbose=verbose)


def load_llama(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    hf_token: Optional[str] = None,
    device_map: str = "auto",
    load_in_4bit: bool = True,
    torch_dtype: "torch.dtype" = torch.bfloat16,
) -> MutableMapping[str, object]:
    """
    Load Llama model with Hugging Face.

    For 70B on a single GPU, keep load_in_4bit=True unless you have enough VRAM.
    """
    model_kwargs: Dict[str, Any] = {
        "device_map": device_map,
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        # "attn_implementation": "flash_attention_2",
    }

    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, token=hf_token, **model_kwargs)
    model.eval()
    return {"tokenizer": tokenizer, "model": model}


def _simplify_category(category_name: str) -> str:
    if category_name.startswith("vehicle."):
        return category_name.split(".", maxsplit=1)[1]
    if category_name.startswith("human.pedestrian"):
        return "pedestrian"
    if category_name.startswith("movable_object."):
        return category_name.split(".", maxsplit=1)[1]
    return category_name.split(".")[-1]


def _safe_velocity_2d(nusc: NuScenes, ann_token: str) -> np.ndarray:
    velocity = np.array(nusc.box_velocity(ann_token)[:2], dtype=np.float32)
    if np.isnan(velocity).any():
        return np.zeros(2, dtype=np.float32)
    return velocity


def _get_ego_pose(nusc: NuScenes, sample_record: Mapping[str, Any]) -> Mapping[str, Any]:
    lidar_token = sample_record["data"]["LIDAR_TOP"]
    sd_record = nusc.get("sample_data", lidar_token)
    return nusc.get("ego_pose", sd_record["ego_pose_token"])


def _estimate_ego_velocity_global(nusc: NuScenes, sample_record: Mapping[str, Any]) -> np.ndarray:
    def _pose_and_time(sample: Mapping[str, Any]) -> Tuple[np.ndarray, float]:
        pose = _get_ego_pose(nusc, sample)
        xy = np.array(pose["translation"][:2], dtype=np.float32)
        timestamp_sec = float(sample["timestamp"]) / 1e6
        return xy, timestamp_sec

    if sample_record["prev"]:
        prev_sample = nusc.get("sample", sample_record["prev"])
        p0, t0 = _pose_and_time(prev_sample)
        p1, t1 = _pose_and_time(sample_record)
    elif sample_record["next"]:
        next_sample = nusc.get("sample", sample_record["next"])
        p0, t0 = _pose_and_time(sample_record)
        p1, t1 = _pose_and_time(next_sample)
    else:
        return np.zeros(2, dtype=np.float32)

    dt = max(t1 - t0, 1e-3)
    return (p1 - p0) / dt


def _rotate_global_to_ego(vec_xy: np.ndarray, ego_quat: Quaternion) -> np.ndarray:
    vec3 = np.array([vec_xy[0], vec_xy[1], 0.0], dtype=np.float32)
    rotated = ego_quat.inverse.rotate(vec3)
    return np.array(rotated[:2], dtype=np.float32)


def _classify_future_movement(speed_mps: float) -> str:
    if speed_mps < 0.2:
        return "stopped"
    return "moving"


def _classify_future_speed(speed_mps: float) -> str:
    if speed_mps < 0.2:
        return "not moving"
    if speed_mps < 2.0:
        return "slow"
    if speed_mps < 6.0:
        return "moderate"
    return "fast"


def _classify_direction(rel_pos_ego: np.ndarray, rel_vel_ego: np.ndarray) -> str:
    distance = float(np.linalg.norm(rel_pos_ego))
    if distance < 1e-3:
        return "near ego vehicle"
    radial_speed = float(np.dot(rel_vel_ego, rel_pos_ego / distance))
    if radial_speed < -0.3:
        return "towards ego vehicle"
    if radial_speed > 0.3:
        return "away from ego vehicle"
    return "crossing relative to ego vehicle"


def _estimate_collision_probability(rel_pos_ego: np.ndarray, rel_vel_ego: np.ndarray) -> Tuple[str, Optional[float]]:
    distance = float(np.linalg.norm(rel_pos_ego))
    if distance < 1.5:
        return "high", 0.0

    closing_speed = -float(np.dot(rel_vel_ego, rel_pos_ego / max(distance, 1e-3)))
    if closing_speed <= 0.05:
        return "low", None

    ttc = distance / closing_speed
    if ttc < 2.0:
        return "high", ttc
    if ttc < 4.0:
        return "medium", ttc
    return "low", ttc


def _classify_interaction(rel_pos_ego: np.ndarray, rel_vel_ego: np.ndarray, ttc: Optional[float]) -> str:
    x, y = float(rel_pos_ego[0]), float(rel_pos_ego[1])
    if ttc is not None and ttc < 2.0:
        return "collision course"
    if x > 0.0 and abs(y) < 2.5 and rel_vel_ego[0] < -0.2:
        return "leading object ahead"
    if abs(x) < 12.0 and abs(y) < 5.0 and abs(rel_vel_ego[1]) > 0.8:
        return "crossing path"
    if x < -2.0 and abs(y) < 2.5 and rel_vel_ego[0] > 0.5:
        return "overtaking from rear"
    return "none"


def _build_visibility_index(
    nusc: NuScenes,
    sample_record: Mapping[str, Any],
    camera_order: Sequence[str],
) -> Dict[str, set]:

    visibility_index: Dict[str, set] = {}
    for cam_name in camera_order:
        if cam_name not in sample_record["data"]:
            visibility_index[cam_name] = set()
            continue
        cam_token = sample_record["data"][cam_name]
        _, boxes, _ = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
        visible_tokens = {box.token for box in boxes if getattr(box, "token", None) is not None}
        visibility_index[cam_name] = visible_tokens
    return visibility_index


def _build_camera_projection_index(
    nusc: NuScenes,
    sample_record: Mapping[str, Any],
    camera_order: Sequence[str],
) -> Dict[str, Dict[str, Sequence[float]]]:
    projection_index: Dict[str, Dict[str, Sequence[float]]] = {}
    for cam_name in camera_order:
        if cam_name not in sample_record["data"]:
            projection_index[cam_name] = {}
            continue

        cam_token = sample_record["data"][cam_name]
        _, boxes, cam_intrinsic = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)

        cam_projection: Dict[str, Sequence[float]] = {}
        for box in boxes:
            ann_token = getattr(box, "token", None)
            if ann_token is None:
                continue

            center = box.center.reshape(3, 1)
            if center[2, 0] <= 0.1:
                continue

            points = view_points(center, np.array(cam_intrinsic), normalize=True)
            u = round(float(points[0, 0]), 1)
            v = round(float(points[1, 0]), 1)
            cam_projection[ann_token] = [u, v]

        projection_index[cam_name] = cam_projection
    return projection_index


def build_scene_packet(
    nusc: NuScenes,
    sample_token: Optional[str] = None,
    sample_idx: int = 0,
    camera_order: Sequence[str] = NUSC_CAMERA_ORDER,
    max_agents: Optional[int] = 25,
) -> Dict[str, Any]:
    """
    Build structured scene annotation packet used for QA generation.

    Output format is aligned with:
    {
      "token": "...",
      "scene_description": "...",
      "ego_attributes": {...},
      "agent_attributes": {"c0": {...}, "c1": {...}, ...}
    }
    """
    if sample_token is None:
        if sample_idx < 0 or sample_idx >= len(nusc.sample):
            raise IndexError(f"sample_idx {sample_idx} out of range [0, {len(nusc.sample) - 1}]")
        sample_record = nusc.sample[sample_idx]
    else:
        sample_record = nusc.get("sample", sample_token)

    scene_record = nusc.get("scene", sample_record["scene_token"])
    scene_description = scene_record.get("description", "")

    ego_pose = _get_ego_pose(nusc, sample_record)

    ego_quat = Quaternion(ego_pose["rotation"])
    ego_xy = np.array(ego_pose["translation"][:2], dtype=np.float32)
    ego_vel_global = _estimate_ego_velocity_global(nusc, sample_record)
    ego_speed = float(np.linalg.norm(ego_vel_global))

    visibility_index = _build_visibility_index(nusc, sample_record, camera_order)
    projection_index = _build_camera_projection_index(nusc, sample_record, camera_order)

    agent_entries = []
    for ann_token in sample_record["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        # filter low visibility
        if ann['visibility_token'] == '1': 
            continue
        obj_xy = np.array(ann["translation"][:2], dtype=np.float32)
        rel_pos_global = obj_xy - ego_xy
        obj_vel_global = _safe_velocity_2d(nusc, ann_token)
        rel_vel_global = obj_vel_global - ego_vel_global

        rel_pos_ego = _rotate_global_to_ego(rel_pos_global, ego_quat)
        rel_vel_ego = _rotate_global_to_ego(rel_vel_global, ego_quat)

        speed = float(np.linalg.norm(obj_vel_global))
        collision_prob, ttc = _estimate_collision_probability(rel_pos_ego, rel_vel_ego)
        interaction = _classify_interaction(rel_pos_ego, rel_vel_ego, ttc)
        direction = _classify_direction(rel_pos_ego, rel_vel_ego)

        assigned_cameras = [
            cam_name for cam_name in camera_order if ann_token in visibility_index.get(cam_name, set())
        ]
        image_coords = {
            cam_name: projection_index[cam_name][ann_token]
            for cam_name in assigned_cameras
            if ann_token in projection_index.get(cam_name, {})
        }

        agent_entries.append(
            {
                "_distance": float(np.linalg.norm(rel_pos_ego)),
                "category": _simplify_category(ann["category_name"]),
                "speed": round(speed, 4) if speed >= 0.2 else 0.0,
                # "assigned_cameras": assigned_cameras,
                "image_coords": image_coords,
                "future movement": _classify_future_movement(speed),
                "future speed": _classify_future_speed(speed),
                "direction": direction,
                "interaction_with_ego_vehicle_type": interaction,
                "probability_of_collision_with_ego_vehicle": collision_prob,
            }
        )

    agent_entries.sort(key=lambda x: x["_distance"])
    if max_agents is not None:
        agent_entries = agent_entries[:max_agents]

    agent_attributes: Dict[str, Any] = {}
    for idx, entry in enumerate(agent_entries):
        key = f"c{idx}"
        cleaned_entry = {k: v for k, v in entry.items() if not k.startswith("_")}
        cleaned_entry["image_tokens"] = [
            f"<{key},{cam_name},{coords[0]},{coords[1]}>"
            for cam_name, coords in cleaned_entry.get("image_coords", {}).items()
        ]
        del cleaned_entry["image_coords"]
        agent_attributes[key] = cleaned_entry

    packet = {
        "token": sample_record["token"],
        "scene_description": scene_description,
        "ego_attributes": {
            "speed": round(ego_speed, 4),
            "future movement": _classify_future_movement(ego_speed),
            "future speed": _classify_future_speed(ego_speed),
        },
        "agent_attributes": agent_attributes,
    }
    return packet


def _format_in_context_examples(in_context_examples: Optional[Sequence[Mapping[str, Any]]]) -> str:
    if not in_context_examples:
        return "[]"
    return json.dumps(in_context_examples, ensure_ascii=False, indent=2)


def build_llama_user_prompt(
    scene_packet: Mapping[str, Any],
) -> str:
    scene_json = json.dumps(scene_packet, ensure_ascii=False, indent=2)

    return (
        "Scene annotation:\n"
        f"{scene_json}\n\n"
    )


def _get_input_device(model: AutoModelForCausalLM) -> "torch.device":
    if hasattr(model, "hf_device_map"):
        for device_value in model.hf_device_map.values():
            if isinstance(device_value, int):
                return torch.device(f"cuda:{device_value}")
            if isinstance(device_value, torch.device):
                return device_value
            if isinstance(device_value, str) and device_value not in {"cpu", "disk"}:
                return torch.device(device_value)
    return next(model.parameters()).device


def _apply_chat_template(tokenizer: AutoTokenizer, messages: Sequence[Mapping[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    system_msg = messages[0]["content"]
    user_msg = messages[1]["content"]
    return f"System:\n{system_msg}\n\nUser:\n{user_msg}\n\nAssistant:\n"


def _repair_trailing_brackets(text: str) -> str:
    chunk = text.rstrip()
    if not chunk:
        return chunk

    opener_for = {"}": "{", "]": "["}
    closer_for = {"{": "}", "[": "]"}
    stack = []
    repaired = []
    quote_char = None
    escape = False

    for char in chunk:
        repaired.append(char)

        if quote_char is not None:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == quote_char:
                quote_char = None
            continue

        if char in {'"', "'"}:
            quote_char = char
            continue

        if char in closer_for:
            stack.append(char)
            continue

        if char in opener_for:
            wanted = opener_for[char]
            while stack and stack[-1] != wanted:
                repaired.insert(len(repaired) - 1, closer_for[stack.pop()])
            if stack and stack[-1] == wanted:
                stack.pop()

    while stack:
        repaired.append(closer_for[stack.pop()])

    return "".join(repaired)


def _json_escape_string(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _sanitize_jsonish_candidate(text: str) -> str:
    chunk = text.strip()
    if not chunk:
        return chunk

    chunk = (
        chunk.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )

    # Remove dangling commas before a closing list/dict.
    chunk = re.sub(r",(\s*[}\]])", r"\1", chunk)

    # Normalize values accidentally emitted with single quotes in an otherwise JSON blob.
    chunk = re.sub(
        r'(:\s*)\'([^\'\\]*(?:\\.[^\'\\]*)*)\'(?=\s*[,}\]])',
        lambda m: f'{m.group(1)}"{_json_escape_string(m.group(2))}"',
        chunk,
    )

    # Repair mismatched quotes such as: "A": 'No."
    chunk = re.sub(
        r'(:\s*)\'([^\'"\n\r\\]*(?:\\.[^\'"\n\r\\]*)*)"(?=\s*[,}\]])',
        lambda m: f'{m.group(1)}"{_json_escape_string(m.group(2))}"',
        chunk,
    )

    return chunk


def _extract_parse_candidates(text: str) -> Sequence[str]:
    stripped = text.strip()
    if not stripped:
        return []

    candidates = [stripped]

    fenced = re.findall(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    candidates.extend(fenced)

    left = stripped.find("{")
    if left != -1:
        candidates.append(stripped[left:])

    right = stripped.rfind("}")
    if left != -1 and right != -1 and right > left:
        candidates.append(stripped[left : right + 1])

    deduped = []
    seen = set()
    for candidate in candidates:
        chunk = candidate.strip()
        if not chunk or chunk in seen:
            continue
        seen.add(chunk)
        deduped.append(chunk)
    return deduped


def _try_parse_json_dict(text: str) -> Optional[Dict[str, Any]]:
    for candidate in _extract_parse_candidates(text):
        sanitized = _sanitize_jsonish_candidate(candidate)
        for chunk in (
            candidate,
            _repair_trailing_brackets(candidate),
            sanitized,
            _repair_trailing_brackets(sanitized),
        ):
            try:
                parsed = json.loads(chunk)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
            try:
                parsed = ast.literal_eval(chunk)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return None


def run_llama(
    scene_packet: Mapping[str, Any],
    SYS_PROMPT: str,
    Llama: Mapping[str, object],
    max_new_tokens: int = 700,
    temperature: float = 0.2,
    top_p: float = 0.95,
    num_retries: int = 3,
) -> Dict[str, Any]:
    """
    Run Llama on one scene packet and parse JSON output with retry.

    Returns:
      {
        "qa_pairs": dict or None,
        "raw_response": str,
        "scene_packet": original packet
      }
    """
    tokenizer = Llama["tokenizer"]
    model = Llama["model"]
    input_device = _get_input_device(model)
    user_prompt = build_llama_user_prompt(
        scene_packet=scene_packet,
    )
    messages = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = _apply_chat_template(tokenizer, messages)
    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {k: v.to(input_device) for k, v in inputs.items()}

    parsed: Optional[Dict[str, Any]] = None
    response = ""
    num_attempts = max(1, int(num_retries))
    for attempt_idx in range(num_attempts):
        attempt_max_new_tokens = int(max_new_tokens * (1.0 + 0.5 * attempt_idx))
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=attempt_max_new_tokens,
                do_sample=True,
                temperature=0.5,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        parsed = _try_parse_json_dict(response)
        if parsed is not None:
            return {"qa_pairs": parsed, "raw_response": response, "scene_packet": dict(scene_packet)}
        
    return {"qa_pairs": parsed, "raw_response": response, "scene_packet": dict(scene_packet)}


def postprocess_jsonl(
    input_jsonl: Union[str, Path],
    output_jsonl: Union[str, Path],
    drop_null_rows: bool = False,
    drop_duplicate_train_idx: bool = False,
) -> None:
    input_jsonl = Path(input_jsonl)
    output_jsonl = Path(output_jsonl)
    if not input_jsonl.exists():
        raise FileNotFoundError(f"postprocess input not found: {input_jsonl}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    repaired = 0
    still_null = 0
    dropped_null = 0
    dropped_duplicate_train_idx = 0
    total = 0
    seen_train_idx = set()
    with input_jsonl.open("r", encoding="utf-8") as src, output_jsonl.open("w", encoding="utf-8") as dst:
        for line_no, line in enumerate(src, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows = _iter_json_dicts_from_jsonl_line(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row at line {line_no} in {input_jsonl}: {exc}") from exc

            for row in rows:
                total += 1
                if row.get("qa_pairs") is None and isinstance(row.get("raw_response"), str):
                    repaired_qas = _try_parse_json_dict(row["raw_response"])
                    if repaired_qas is not None:
                        row["qa_pairs"] = repaired_qas
                        repaired += 1
                    else:
                        still_null += 1

                if drop_null_rows and row.get("qa_pairs") is None:
                    dropped_null += 1
                    continue

                train_idx = row.get("train_idx", None)
                if drop_duplicate_train_idx and isinstance(train_idx, int):
                    if train_idx in seen_train_idx:
                        dropped_duplicate_train_idx += 1
                        continue
                    seen_train_idx.add(train_idx)

                dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[postprocess] input={input_jsonl} output={output_jsonl} "
        f"total={total} repaired={repaired} still_null={still_null} "
        f"dropped_null={dropped_null} dropped_duplicate_train_idx={dropped_duplicate_train_idx}"
    )


# def generate_qa_for_sample(
#     nusc: NuScenes,
#     Llama: Mapping[str, object],
#     sample_token: Optional[str] = None,
#     sample_idx: int = 0,
#     in_context_examples: Optional[Sequence[Mapping[str, Any]]] = None,
#     qa_per_category: int = 5,
#     max_agents: Optional[int] = 25,
# ) -> Dict[str, Any]:
#     """End-to-end helper: build scene packet then run Llama generation."""
#     scene_packet = build_scene_packet(
#         nusc=nusc,
#         sample_token=sample_token,
#         sample_idx=sample_idx,
#         max_agents=max_agents,
#     )
#     return run_llama(
#         scene_packet=scene_packet,
#         SYS_PROMPT=SYS_PROMPT,
#         Llama=Llama,
#         in_context_examples=in_context_examples,
#         qa_per_category=qa_per_category,
#     )

def _load_infos_from_ann_file(ann_file: Union[str, Path]) -> Sequence[Mapping[str, Any]]:
    ann_file = Path(ann_file)
    if not ann_file.exists():
        raise FileNotFoundError(f"ann_file not found: {ann_file}")
    with ann_file.open("rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict) or "infos" not in data or not isinstance(data["infos"], list):
        raise ValueError(f"Invalid ann_file format, expected dict with list key 'infos': {ann_file}")
    return data["infos"]


def _parse_dtype(dtype_name: str) -> "torch.dtype":
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _iter_json_dicts_from_jsonl_line(line: str) -> Sequence[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    idx = 0
    parsed_rows = []
    line = line.strip()
    while idx < len(line):
        while idx < len(line) and line[idx].isspace():
            idx += 1
        if idx >= len(line):
            break
        row, next_idx = decoder.raw_decode(line, idx)
        if not isinstance(row, dict):
            raise ValueError("Expected each JSONL row to decode to an object.")
        parsed_rows.append(row)
        idx = next_idx
    return parsed_rows


def _load_done_tokens(output_jsonl: Path) -> set:
    done_tokens = set()
    if not output_jsonl.exists():
        return done_tokens
    with output_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                for line_context in _iter_json_dicts_from_jsonl_line(line):
                    token = line_context.get("token", None)
                    if isinstance(token, str) and line_context.get("qa_pairs", None) is not None:
                        done_tokens.add(token)
                
            except Exception:
                continue
    return done_tokens


def _append_jsonl(output_jsonl: Path, row: Mapping[str, Any]) -> None:
    with output_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NuScenes QA with Llama.")
    parser.add_argument("--postprocess-input-jsonl", type=str, default=None)
    parser.add_argument("--postprocess-output-jsonl", type=str, default=None)
    parser.add_argument("--drop-null-rows", action="store_true")
    parser.add_argument("--drop-duplicate-train-idx", action="store_true")
    parser.add_argument("--dataroot", type=str, default="./data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument(
        "--ann-file",
        type=str,
        default="./data/nuscenes/vad_nuscenes_infos_temporal_train.pkl",
        help="Training/validation info pickle used by VAD dataset.",
    )
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=-1, help="exclusive end; -1 means until end")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means unlimited")
    parser.add_argument("--max-agents", type=int, default=25)
    parser.add_argument("--qa-per-category", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--num-retries", type=int, default=3)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-jsonl", type=str, default="./output_llava_v2/nuscenes_driveqa_train.jsonl")

    parser.add_argument("--model-name", type=str, default="meta-llama/Meta-Llama-3-70B-Instruct")
    parser.add_argument("--hf-token", type=str, default=None, help="or set HF_TOKEN env var")
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    if args.postprocess_input_jsonl is not None:
        if args.postprocess_output_jsonl is None:
            raise ValueError("--postprocess-output-jsonl is required when postprocessing.")
        postprocess_jsonl(
            args.postprocess_input_jsonl,
            args.postprocess_output_jsonl,
            drop_null_rows=args.drop_null_rows,
            drop_duplicate_train_idx=args.drop_duplicate_train_idx,
        )
        return

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if hf_token is None:
        raise ValueError("Missing Hugging Face token. Pass --hf-token or set HF_TOKEN.")

    infos = _load_infos_from_ann_file(args.ann_file)
    total = len(infos)
    start_idx = max(args.start_idx, 0)
    end_idx = total if args.end_idx < 0 else min(args.end_idx, total)
    if start_idx >= end_idx:
        raise ValueError(f"Invalid range: start_idx={start_idx}, end_idx={end_idx}, total={total}")

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_tokens = _load_done_tokens(output_jsonl) if args.resume else set()

    llama = load_llama(
        model_name=args.model_name,
        hf_token=hf_token,
        device_map=args.device_map,
        load_in_4bit=(not args.no_4bit),
        torch_dtype=_parse_dtype(args.dtype),
    )
    nusc = load_nuscenes_dataset(args.dataroot, version=args.version)

    written = 0
    skipped = 0
    failed = 0
    t0 = time.time()
    print("[Info] Total samples:", total)
    for train_idx in range(start_idx, end_idx):
        if args.max_samples > 0 and written >= args.max_samples:
            break

        token = infos[train_idx]["token"]
        if token in done_tokens:
            skipped += 1
            continue

        try:
            scene_packet = build_scene_packet(
                nusc=nusc,
                sample_token=token,
                max_agents=args.max_agents,
            )
            result = run_llama(
                scene_packet=scene_packet,
                SYS_PROMPT=SYS_PROMPT,
                Llama=llama,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                num_retries=args.num_retries,
            )
            row = {
                "train_idx": train_idx,
                "token": token,
                "qa_pairs": result.get("qa_pairs", None),
                "raw_response": result.get("raw_response", ""),
            }
            _append_jsonl(output_jsonl, row)
            written += 1

            if args.print_every > 0 and written % args.print_every == 0:
                elapsed = time.time() - t0
                print(
                    f"[progress] written={written} skipped={skipped} failed={failed} "
                    f"last_train_idx={train_idx} elapsed_sec={elapsed:.1f}"
                )
        except Exception as exc:
            failed += 1
            _append_jsonl(
                output_jsonl,
                {
                    "train_idx": train_idx,
                    "token": token,
                    "error": str(exc),
                },
            )

    elapsed = time.time() - t0
    print(
        f"[done] range=[{start_idx},{end_idx}) written={written} skipped={skipped} "
        f"failed={failed} output={output_jsonl} elapsed_sec={elapsed:.1f}"
    )


if __name__ == "__main__":
    main()

"""
HF_TOKEN="$HF_TOKEN" python tools/generate_nusc_QA.py \
  --ann-file ./data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
  --output-jsonl ./data/nuscenes/nuscenes_driveqa_train.jsonl \
  --start-idx 0 --end-idx 100 --resume

sample response:
{
    "train_idx": 2073, 
    "token": "8c995fe75e4b40898d4926d01156db02", 
    "qa_pairs": 
        {
            "Perception": [
                {"Q": "What is the category of the object in front of the ego vehicle?", "A": "Traffic cone"}, 
                {"Q": "Are there any pedestrians in the crosswalk?", "A": "Yes, there is one pedestrian in the crosswalk."}, 
                {"Q": "What is the direction of the truck to the front left of the ego vehicle?", "A": "Crossing relative to the ego vehicle"}, 
                {"Q": "How many traffic cones are there in the scene?", "A": "Five traffic cones are present in the scene."}, 
                {"Q": "Is there any construction work going on in the scene?", "A": "Yes, there is construction work going on in the scene."}], 
            "Prediction": [
                {"Q": "What object should the ego vehicle notice first when moving forward? What is the state of the object and what action should the ego vehicle take?", "A": "Notice the traffic cone in front. It is stationary, so the ego vehicle should slow down and prepare to stop."}, 
                {"Q": "What will the pedestrian in the crosswalk do next?", "A": "The pedestrian will continue moving slowly towards the ego vehicle."}, 
                {"Q": "What will the truck to the front left of the ego vehicle do next?", "A": "The truck will remain stationary."}, 
                {"Q": "What object should the ego vehicle notice second when moving forward? What is the state of the object and what action should the ego vehicle take?", "A": "Notice the pedestrian in the crosswalk. The pedestrian is moving slowly, so the ego vehicle should slow down and prepare to stop."}, 
                {"Q": "What will the traffic cones in the scene do next?", "A": "The traffic cones will remain stationary."}], 
            "Planning": [
                {"Q": "What is the probability of colliding with the pedestrian in the crosswalk if the ego vehicle continues moving forward?", "A": "Medium"}, 
                {"Q": "What is the safest action for the ego vehicle to take in this scenario?", "A": "Slow down and prepare to stop to avoid colliding with the pedestrian and other objects."}, 
                {"Q": "What is the probability of colliding with the traffic cone in front of the ego vehicle if the ego vehicle continues moving forward?", "A": "Medium"}, 
                {"Q": "What is the safest speed for the ego vehicle to maintain in this scenario?", "A": "A slow speed to ensure safe stopping distance from the pedestrian and other objects."}, 
                {"Q": "What is the safest direction for the ego vehicle to move in this scenario?", "A": "Slightly offset to the right to avoid colliding with the pedestrian and other objects."}]}
            }
"""
