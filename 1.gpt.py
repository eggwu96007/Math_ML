# step1_gpt.py

import os
import re
import ast
import base64
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

# ==================== 1. 本地環境與資料載入 ====================

IMAGE_DIR = "./images/images"

df_sampled = pd.read_csv("sampled_math_tasks.csv")

print(f"📋 成功載入資料集！總計: {len(df_sampled)} 題")
print(df_sampled["modality"].value_counts())
print("─" * 60)

# ==================== 2. GPT 初始化 ====================

OPENAI_API_KEY = ""

openai_client = OpenAI(
    api_key=OPENAI_API_KEY
)

# ==================== 3. GPT 批次推論 ====================

gpt_results = []

print("\n🚀 開始執行 GPT-5.5 推論...")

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

    img_paths = [
        os.path.join(IMAGE_DIR, f)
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

#         prompt_with_constraint = (
#     question_text
#     + "\nAnswer the question. "
#       "Return ONLY one capital letter: A, B, C, or D. "
#       "Do not include explanation."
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
    # GPT 推論
    # --------------------

    try:

        content_gpt = []

        for img_path in img_paths:

            with open(img_path, "rb") as f:
                b64 = base64.b64encode(
                    f.read()
                ).decode("utf-8")

            content_gpt.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}"
                    }
                }
            )

        content_gpt.append(
            {
                "type": "text",
                "text": prompt_with_constraint
            }
        )

        response = openai_client.chat.completions.create(
            model="gpt-5.5",
            messages=[
                {
                    "role": "user",
                    "content": content_gpt
                }
            ],
            temperature=1.0
        )


        gpt_raw_output = response.choices[0].message.content

        # --------------------
        # 答案擷取
        # --------------------

        if ans_type == "choice":

            gpt_opts = re.findall(
                r"\b([A-D])\b",
                gpt_raw_output
            )

            gpt_ans = (
                gpt_opts[-1]
                if gpt_opts
                else "N/A"
            )

        else:

            gpt_braces = re.findall(
                r"\[(.*?)\]",
                gpt_raw_output
            )

            gpt_ans = (
                gpt_braces[-1].strip()
                if gpt_braces
                else "N/A"
            )

    except Exception as e:

        gpt_raw_output = f"API Error: {str(e)}"
        gpt_ans = "ERROR"

    # --------------------
    # 正確率判定
    # --------------------

    gpt_correct = (
        gpt_ans.strip().lower()
        == expected_answer.lower()
    )

    # --------------------
    # 紀錄
    # --------------------

    gpt_results.append(
        {
            "problem_id": problem_id,
            "modality": modality,
            "answer_type": ans_type,
            "ground_truth": expected_answer,
            "gpt_answer": gpt_ans,
            "gpt_correct": gpt_correct,
            "gpt_response": gpt_raw_output
        }
    )

    # 每20題備份一次
    if len(gpt_results) % 20 == 0:

        pd.DataFrame(
            gpt_results
        ).to_csv(
            "gpt_results_backup.csv",
            index=False
        )

# ==================== 4. 輸出 ====================

gpt_df = pd.DataFrame(gpt_results)

gpt_df.to_csv(
    "gpt_results.csv",
    index=False
)

print("\n✅ GPT 推論完成")
print(f"共完成 {len(gpt_df)} 題")

acc = gpt_df["gpt_correct"].mean() * 100

print(f"GPT-5.5 Accuracy = {acc:.2f}%")
print("💾 已儲存至 gpt_results.csv")