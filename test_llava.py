system_prompt = "You are an autonomous driving geometric perception module. Your task is to extract STRICTLY geometric and topological features from the ego-vehicle's perspective. \
DO NOT output conversational text, explanations, or safety advice. \
Output ONLY a JSON object matching the requested schema. Use ONLY the vocabulary provided in the options."

user_prompt = """Analyze the road geometry ahead and provide the planning constraints.

Choices for "curvature": ["Straight", "Gentle Left", "Sharp Left", "Gentle Right", "Sharp Right"]
Choices for "lateral_constraint_left": ["Lane Line", "Curb", "Wall", "Vegetation", "None"]
Choices for "lateral_constraint_right": ["Lane Line", "Curb", "Wall", "Vegetation", "None"]
Choices for "required_heading_change": ["Maintain", "Steer Left", "Steer Right"]
Choices for "speed_profile": ["Maintain", "Decelerate", "Stop"]

Output JSON format:
{
  "geometry": {
    "curvature": "...",
    "lateral_constraint_left": "...",
    "lateral_constraint_right": "..."
  },
  "action_constraint": {
    "required_heading_change": "...",
    "speed_profile": "..."
  }
}"""
import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


def move_inputs_to_device(batch, device, model_dtype):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if torch.is_floating_point(value):
                moved[key] = value.to(device=device, dtype=model_dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def get_model_device(model):
    return next(model.parameters()).device


model_card = "Qwen/Qwen3.5-27B"

# 1. 載入模型與 processor
config = AutoConfig.from_pretrained(model_card, trust_remote_code=True)
print(f"model_type: {config.model_type}")
print(f"architectures: {getattr(config, 'architectures', None)}")

model = AutoModelForImageTextToText.from_pretrained(
    model_card,
    torch_dtype=torch.float16,
    device_map="cuda:0",
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained(model_card, trust_remote_code=True)

# config
gen_kwargs = {
    "max_new_tokens": 4096,
    "do_sample": True,
    "temperature": 0.6,
    "top_p": 0.85,
    "top_k": 20,
    "min_p": 0.05,
    "repetition_penalty": 1.2,
    "use_cache": True,
}

# 2. 手動載入圖片
# img_path = "/media/user/data1/shu_wei/VAD/data/nuscenes/samples/CAM_FRONT/n015-2018-09-27-15-33-17+0800__CAM_FRONT__1538033961162460.jpg"
img_path = "/media/user/data1/shu_wei/VAD/data/nuscenes/samples/CAM_FRONT/n015-2018-09-27-15-33-17+0800__CAM_FRONT__1538033988162460.jpg"
image = Image.open(img_path).convert("RGB")

# 3. 準備 Prompt
conversation = [
    {"role": "system", "content": system_prompt},

    {
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": user_prompt,
            },
        ],
    },
]

prompt = processor.apply_chat_template(
    conversation,
    tokenize=False,
    add_generation_prompt=True,
)

# 4. 將圖片與文字一起送入 processor
inputs = processor(images=image, text=prompt, return_tensors="pt")
inputs = move_inputs_to_device(inputs, get_model_device(model), model.dtype)
for key, value in inputs.items():
    if torch.is_tensor(value):
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}")
    else:
        print(f"{key}: {type(value).__name__}")
print(prompt)

# 5. 生成
with torch.inference_mode():
    generate_ids = model.generate(
        **inputs,
        **gen_kwargs,
        # max_new_tokens=1024,
        # do_sample=False,
        # use_cache=True,
    )

# 6. 只解碼新生成的 token，避免把整段 prompt 一起印出來
prompt_length = inputs["input_ids"].shape[-1]
generated_ids = generate_ids[:, prompt_length:]
response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
print(response)
