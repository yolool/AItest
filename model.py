import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LORA_PATH  = "yolool12/qwen-cyber-lora"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    dtype=torch.float16,
)

model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

# Verify LoRA
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
all_params = sum(p.numel() for p in model.parameters())
print(f"Trainable params : {trainable:,} / {all_params:,}")
print(f"Active adapters  : {model.active_adapters}")

if trainable == 0:
    print("WARNING: 0 trainable params — forcing LoRA weights...")
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable after fix: {trainable:,}")


def generate_response(user_input):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a cybersecurity assistant. You only answer questions about "
                "cybersecurity topics: attacks, vulnerabilities, malware, threats, "
                "defenses, and security best practices. "
                "If the question is not related to cybersecurity, politely refuse and "
                "tell the user you can only help with cybersecurity topics."
            ),
        },
        {"role": "user", "content": user_input},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
