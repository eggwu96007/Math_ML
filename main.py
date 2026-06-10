# 七、測試抽樣資料並分析
import os
import re
import ast
import base64
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from openai import OpenAI
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import scipy.stats as stats
from statsmodels.stats.contingency_tables import mcnemar

# ==================== 1. 本地環境與資料載入 ====================
IMAGE_DIR = "./images/images"  # 請修改為你本地實體圖片的資料夾路徑

# 直接讀取你上傳的精準抽樣檔案
df_sampled = pd.read_csv("sampled_math_tasks.csv")
print(f"📋 成功載入自訂資料集！總計: {len(df_sampled)} 題。")
print(df_sampled['modality'].value_counts()) # 印出文字(text)與圖片(vision)的題數
print("─" * 60)

# ==================== 2. 模型初始化 ====================
model_id = "Qwen/Qwen2-VL-7B-Instruct"
print(f"🤖 正在載入本地開源模型 [{model_id}]...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

print("🧠 正在初始化遠端 GPT-4o-mini 客戶端...")
openai.api_key = os.getenv("OPENAI_API_KEY")

openai_client = OpenAI(
    api_key=OPENAI_API_KEY
)

# ==================== 修改後的 3. 雙模型批次推論迴圈 ====================
results_log = []
print("\n🚀 開始執行雙模型對比推論（動態題型適配版）...")

for idx, row in tqdm(df_sampled.iterrows(), total=len(df_sampled)):
    problem_id = row['problem_id']
    question_text = row['question']
    expected_answer = str(row['answer']).strip()
    modality = row['modality'].strip()

    # 🌟 核心修改點 1：讀取題型
    # 如果你的 CSV 欄位名稱叫 'answer_type'，請用 row['answer_type']；否則預設判斷
    ans_type = str(row['answer_type']).strip().lower() if 'answer_type' in row else 'choice'

    # 解析圖片列表
    img_files = ast.literal_eval(row['input_image'])
    loaded_images = [Image.open(os.path.join(IMAGE_DIR, f)) for f in img_files if os.path.exists(os.path.join(IMAGE_DIR, f))]
    img_paths = [os.path.join(IMAGE_DIR, f) for f in img_files if os.path.exists(os.path.join(IMAGE_DIR, f))]

    # 🌟 核心修改點 2：根據題型給予不同的 Prompt 限制
    if ans_type == 'choice':
        prompt_with_constraint = question_text + "\nPlease reason step by step, and finally conclude with 'Therefore, the correct answer is [Option]' where [Option] is one of A, B, C, D."
    else:
        # 針對填空非選擇題，要求模型把最後的答案數字或文本包在方括號中
        prompt_with_constraint = question_text + f"\nPlease reason step by step, and finally conclude your answer inside square brackets, like: 'Therefore, the correct answer is [your_answer]'."

    # ----- [A. 本地 Qwen2-VL-7B 推論] -----
    content_qwen = [{"type": "image", "image": img} for img in loaded_images]
    content_qwen.append({"type": "text", "text": prompt_with_constraint})

    text_qwen = processor.apply_chat_template([{"role": "user", "content": content_qwen}], tokenize=False, add_generation_prompt=True)
    inputs_qwen = processor(text=[text_qwen], images=loaded_images if loaded_images else None, padding=True, return_tensors="pt").to("cuda")

    with torch.no_grad():
        gen_ids = model.generate(**inputs_qwen, max_new_tokens=256)
    gen_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs_qwen.input_ids, gen_ids)]
    qwen_raw_output = processor.batch_decode(gen_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    # 🌟 核心修改點 3：雙軌制答案擷取邏輯 (Qwen)
    if ans_type == 'choice':
        qwen_opts = re.findall(r'\b([A-D])\b', qwen_raw_output)
        qwen_ans = qwen_opts[-1] if qwen_opts else "N/A"
    else:
        # 擷取最後一個中括號內的內容
        qwen_braces = re.findall(r'\[(.*?)\]', qwen_raw_output)
        qwen_ans = qwen_braces[-1].strip() if qwen_braces else "N/A"

    del inputs_qwen, gen_ids, gen_ids_trimmed
    torch.cuda.empty_cache()

    # ----- [B. 遠端 GPT-4o-mini 推論] -----
    try:
        content_gpt = []
        for img_path in img_paths:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode('utf-8')
            content_gpt.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content_gpt.append({"type": "text", "text": prompt_with_constraint})

        response = openai_client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": content_gpt}], max_tokens=256, temperature=0.0
        )
        gpt_raw_output = response.choices[0].message.content

        # 🌟 核心修改點 4：雙軌制答案擷取邏輯 (GPT)
        if ans_type == 'choice':
            gpt_opts = re.findall(r'\b([A-D])\b', gpt_raw_output)
            gpt_ans = gpt_opts[-1] if gpt_opts else "N/A"
        else:
            gpt_braces = re.findall(r'\[(.*?)\]', gpt_raw_output)
            gpt_ans = gpt_braces[-1].strip() if gpt_braces else "N/A"

    except Exception as e:
        gpt_raw_output = f"API Error: {str(e)}"
        gpt_ans = "ERROR"

    # ----- [C. 儲存結果] -----
    # 文字比對時忽略大小寫與前後空格，增加容錯率
    qwen_correct = (qwen_ans.strip().lower() == expected_answer.lower())
    gpt_correct = (gpt_ans.strip().lower() == expected_answer.lower())

    results_log.append({
        "problem_id": problem_id,
        "modality": modality,
        "answer_type": ans_type,
        "ground_truth": expected_answer,
        "qwen_answer": qwen_ans,
        "qwen_correct": qwen_correct,
        "gpt_answer": gpt_ans,
        "gpt_correct": gpt_correct,
        "qwen_response": qwen_raw_output,
        "gpt_response": gpt_raw_output
    })

# 將最終數據轉成 DataFrame 儲存
df_res = pd.DataFrame(results_log)
df_res.to_csv("final_matched_results.csv", index=False)

# ==================== 4. 統計數據產出與檢定 ====================
print("\n" + "═"*20 + " 📊 數據一：組內比較（文字 vs 圖片） " + "═"*20)
# 分別計算 Qwen 和 GPT 的文字與圖片正確率，並跑 Fisher 檢定
for model_name, col_name in [("🤖 Qwen2-VL-7B", "qwen_correct"), ("🧠 GPT-4o-mini", "gpt_correct")]:
    df_text = df_res[df_res['modality'] == 'text']
    df_vision = df_res[df_res['modality'] == 'vision']

    txt_acc = df_text[col_name].mean() * 100
    vis_acc = df_vision[col_name].mean() * 100

    print(f"【{model_name}】")
    print(f"  - 純文字題正確率: {txt_acc:.2f}% (答對 {df_text[col_name].sum()}/{len(df_text)} 題)")
    print(f"  - 多圖片題正確率: {vis_acc:.2f}% (答對 {df_vision[col_name].sum()}/{len(df_vision)} 題)")

    # 建立 2x2 列聯表用於 Fisher Exact Test
    contingency_matrix = pd.crosstab(df_res['modality'], df_res[col_name])
    # 確保矩陣是 2x2 結構
    if contingency_matrix.shape == (2, 2):
        _, p_fisher = stats.fisher_exact(contingency_matrix)
        print(f"  - 費雪確切檢定 p-value: {p_fisher:.4f} " + ("👉 [統計顯著差異]" if p_fisher < 0.05 else "👉 [無顯著差異]"))
    else:
        print("  - 數據型態不足（可能全對或全錯），無法計算 Fisher 檢定。")
    print("-" * 50)


print("\n" + "═"*20 + " 📊 數據二：組間比較（開源 vs 閉源） " + "═"*20)
# 總體題目的麥氏檢定
m_table_all = pd.crosstab(df_res['qwen_correct'], df_res['gpt_correct'])
print("總體 2x2 模型不一致性列聯表:")
print(m_table_all)
try:
    p_between_all = mcnemar(m_table_all, exact=True).pvalue
    print(f"  ➡️ 總體模型間對比 (McNemar) p-value: {p_between_all:.5f} " + ("👉 [開閉源有顯著實力差距]" if p_between_all < 0.05 else "👉 [開閉源實力無顯著差異]"))
except Exception as e:
    print(f"  - 總體麥氏檢定無法計算: {e}")

print("\n" + "─" * 20 + " 💡 進階加分數據：分題型組間比較 " + "─" * 20)
# 另外分開幫你算【純文字題下】與【圖片題下】兩模型對比，讓論文更豐富
for mode in ['text', 'vision']:
    df_sub = df_res[df_res['modality'] == mode]
    m_table_sub = pd.crosstab(df_sub['qwen_correct'], df_sub['gpt_correct'])
    try:
        p_sub = mcnemar(m_table_sub, exact=True).pvalue
        print(f"  - 在 [{mode}] 題型下，兩模型對比 p-value: {p_sub:.5f} " + ("(顯著)" if p_sub < 0.05 else "(不顯著)"))
    except:
        pass

print("\n═" * 60)
print("💾 所有的答題對齊紀錄與統計基礎數據已儲存至 'final_matched_results.csv'！")