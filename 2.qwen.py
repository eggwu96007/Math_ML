# step2_qwen.py

import os
import re
import ast
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# ==================== 1. 本地環境與資料載入 ====================

IMAGE_DIR = "./images/images"

df_sampled = pd.read_csv("sampled_math_tasks.csv")

print(f"📋 成功載入資料集！總計: {len(df_sampled)} 題")
print(df_sampled["modality"].value_counts())
print("─" * 60)

# ==================== 2. Qwen2-VL 初始化 ====================

model_id = "Qwen/Qwen2-VL-7B-Instruct"

print(f"🤖 正在載入模型 [{model_id}]...")

model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(
    model_id
)

# ==================== 3. Qwen 批次推論 ====================

qwen_results = []

print("\n🚀 開始執行 Qwen2-VL 推論...")

for idx, row in tqdm(df_sampled.iterrows(), total=len(df_sampled)):

    problem_id = row["problem_id"]
    question_text = row["question"]
    expected_answer = str(row["answer"]).strip()
    modality = row["modality"].strip()

    ans_type = (
        str(row["answer_type"]).strip().lower()
        if "answer_type" in row
        else "choice"
    )

    # --------------------
    # 讀取圖片
    # --------------------

    img_files = ast.literal_eval(row["input_image"])

    loaded_images = [
        Image.open(os.path.join(IMAGE_DIR, f))
        for f in img_files
        if os.path.exists(os.path.join(IMAGE_DIR, f))
    ]

    # --------------------
    # Prompt
    # --------------------

    if ans_type == "choice":
        prompt_with_constraint = (
            question_text
            + "\nPlease reason step by step, and finally conclude with "
              "'Therefore, the correct answer is [Option]' "
              "where [Option] is one of A, B, C, D."
        )

        # prompt_with_constraint = (
        #     question_text
        #     + "\nPlease reason step by step, and finally conclude with "
        #       "'Therefore, the correct answer is [Option]' "
        #       "where [Option] is one of A, B, C, D."
        # )

    else:
         prompt_with_constraint = (
    question_text
    + "\nAnswer the question. "
      "Return ONLY the final answer. "
      "Do not include explanation."
)

        # prompt_with_constraint = (
        #     question_text
        #     + "\nPlease reason step by step, and finally conclude your answer "
        #       "inside square brackets, like: "
        #       "'Therefore, the correct answer is [your_answer]'."
        # )

    # --------------------
    # Qwen 推論
    # --------------------

    content_qwen = [
        {"type": "image", "image": img}
        for img in loaded_images
    ]

    content_qwen.append(
        {
            "type": "text",
            "text": prompt_with_constraint
        }
    )

    text_qwen = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": content_qwen
            }
        ],
        tokenize=False,
        add_generation_prompt=True
    )

    inputs_qwen = processor(
        text=[text_qwen],
        images=loaded_images if loaded_images else None,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():

        gen_ids = model.generate(
            **inputs_qwen,
            max_new_tokens=256
        )

    gen_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids
        in zip(inputs_qwen.input_ids, gen_ids)
    ]

    qwen_raw_output = processor.batch_decode(
        gen_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    # --------------------
    # 答案擷取
    # --------------------

    if ans_type == "choice":

        qwen_opts = re.findall(
            r"\b([A-D])\b",
            qwen_raw_output
        )

        qwen_ans = (
            qwen_opts[-1]
            if qwen_opts
            else "N/A"
        )

    else:

        qwen_braces = re.findall(
            r"\[(.*?)\]",
            qwen_raw_output
        )

        qwen_ans = (
            qwen_braces[-1].strip()
            if qwen_braces
            else "N/A"
        )

    # --------------------
    # 正確率判定
    # --------------------

    qwen_correct = (
        qwen_ans.strip().lower()
        == expected_answer.lower()
    )

    # --------------------
    # 紀錄
    # --------------------

    qwen_results.append(
        {
            "problem_id": problem_id,
            "modality": modality,
            "answer_type": ans_type,
            "ground_truth": expected_answer,
            "qwen_answer": qwen_ans,
            "qwen_correct": qwen_correct,
            "qwen_response": qwen_raw_output
        }
    )

    # GPU記憶體釋放
    del inputs_qwen, gen_ids, gen_ids_trimmed
    torch.cuda.empty_cache()

    # 每20題備份一次

    if len(qwen_results) % 20 == 0:

        pd.DataFrame(
            qwen_results
        ).to_csv(
            "qwen_results_backup.csv",
            index=False
        )

# ==================== 4. 輸出 ====================

qwen_df = pd.DataFrame(qwen_results)

qwen_df.to_csv(
    "qwen_results.csv",
    index=False
)

acc = qwen_df["qwen_correct"].mean() * 100

print("\n✅ Qwen2-VL 推論完成")
print(f"共完成 {len(qwen_df)} 題")
print(f"Qwen2-VL Accuracy = {acc:.2f}%")
print("💾 已儲存至 qwen_results.csv")