import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration
from PIL import Image
import requests

# 1. 載入模型
model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf", 
    torch_dtype=torch.float16, 
    device_map="cuda:0"
)
processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")

# 2. 手動載入圖片 (這是 apply_chat_template 沒幫你做的部分)
url = "https://www.ilankelman.org/stopsigns/australia.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# 3. 準備 Prompt
# 注意：LLaVA 1.5 的標準 Prompt 格式通常是 "USER: <image>\n<prompt>\nASSISTANT:"
# 你可以用 apply_chat_template 生成這個格式的字串，或者直接手寫
conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image"},  # 這裡只當作佔位符
            {"type": "text", "text": "What is shown in this image?"},
        ],
    },
]

# 取得格式化後的文字 Prompt (例如: "USER: <image>\nWhat is shown in this image? ASSISTANT:")
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

# 4. 將圖片與文字一起送入 Processor
inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)

# 5. 生成
generate_ids = model.generate(**inputs, max_new_tokens=50)
output = processor.batch_decode(generate_ids, skip_special_tokens=True)

# 6. 清理輸出 (把輸入的 prompt 去掉，只留回答)
# batch_decode 會包含輸入的 prompt，你可以手動 split
response = output[0].split("ASSISTANT:")[-1].strip()
print(response)