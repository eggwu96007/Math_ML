import pandas as pd
import scipy.stats as stats
from statsmodels.stats.contingency_tables import mcnemar

# ====================
# 1. 載入結果
# ====================

gpt_df = pd.read_csv("gpt5.5_V2_results.csv")
qwen_df = pd.read_csv("qwenV2_results.csv")

print(f"GPT結果：{len(gpt_df)} 題")
print(f"Qwen結果：{len(qwen_df)} 題")

# ====================
# 2. 合併資料
# ====================

df_res = pd.merge(
    gpt_df,
    qwen_df,
    on=[
        "problem_id",
        "modality",
        "answer_type",
        "ground_truth"
    ],
    how="inner"
)

print(f"成功配對：{len(df_res)} 題")

# 存一份最終配對結果

df_res.to_csv(
    "final_matched_results.csv",
    index=False
)

# ====================
# 3. 組內比較
# Text vs Vision
# ====================

print("\n" + "═"*20 + " 📊 數據一：組內比較（文字 vs 圖片） " + "═"*20)

for model_name, col_name in [

    ("🤖 Qwen2-VL-7B", "qwen_correct"),

    ("🧠 GPT-4o-mini", "gpt_correct")

]:

    df_text = df_res[
        df_res["modality"] == "text"
    ]

    df_vision = df_res[
        df_res["modality"] == "vision"
    ]

    txt_acc = (
        df_text[col_name].mean() * 100
    )

    vis_acc = (
        df_vision[col_name].mean() * 100
    )

    print(f"\n【{model_name}】")

    print(
        f"  - 純文字題正確率: "
        f"{txt_acc:.2f}% "
        f"(答對 {df_text[col_name].sum()}/{len(df_text)} 題)"
    )

    print(
        f"  - 多圖片題正確率: "
        f"{vis_acc:.2f}% "
        f"(答對 {df_vision[col_name].sum()}/{len(df_vision)} 題)"
    )

    contingency_matrix = pd.crosstab(
        df_res["modality"],
        df_res[col_name]
    )

    if contingency_matrix.shape == (2, 2):

        _, p_fisher = stats.fisher_exact(
            contingency_matrix
        )

        print(
            f"  - Fisher Exact Test p-value: "
            f"{p_fisher:.4f} "
            + (
                "👉 [統計顯著差異]"
                if p_fisher < 0.05
                else "👉 [無顯著差異]"
            )
        )

    else:

        print(
            "  - 數據不足，無法計算 Fisher 檢定"
        )

    print("-" * 50)

# ====================
# 4. 組間比較
# GPT vs Qwen
# ====================

print(
    "\n"
    + "═"*20
    + " 📊 數據二：組間比較（開源 vs 閉源） "
    + "═"*20
)

m_table_all = pd.crosstab(
    df_res["qwen_correct"],
    df_res["gpt_correct"]
)

print("\n總體 2x2 模型不一致性列聯表：")
print(m_table_all)

try:

    p_between_all = mcnemar(
        m_table_all,
        exact=True
    ).pvalue

    print(
        f"\n➡️ 總體模型間對比 "
        f"(McNemar) p-value: "
        f"{p_between_all:.5f} "
        + (
            "👉 [開閉源有顯著實力差距]"
            if p_between_all < 0.05
            else "👉 [開閉源實力無顯著差異]"
        )
    )

except Exception as e:

    print(
        f"總體麥氏檢定無法計算: {e}"
    )

# ====================
# 5. 分題型組間比較
# ====================

print(
    "\n"
    + "─"*20
    + " 💡 進階加分數據：分題型組間比較 "
    + "─"*20
)

for mode in ["text", "vision"]:

    df_sub = df_res[
        df_res["modality"] == mode
    ]

    m_table_sub = pd.crosstab(
        df_sub["qwen_correct"],
        df_sub["gpt_correct"]
    )

    try:

        p_sub = mcnemar(
            m_table_sub,
            exact=True
        ).pvalue

        print(
            f"  - 在 [{mode}] 題型下，"
            f"兩模型對比 p-value: "
            f"{p_sub:.5f} "
            + (
                "(顯著)"
                if p_sub < 0.05
                else "(不顯著)"
            )
        )

    except Exception:

        print(
            f"  - [{mode}] 題型資料不足"
        )

# ====================
# 6. 總體正確率
# ====================

print(
    "\n"
    + "═"*20
    + " 📈 Overall Accuracy "
    + "═"*20
)

qwen_acc = (
    df_res["qwen_correct"].mean()
    * 100
)

gpt_acc = (
    df_res["gpt_correct"].mean()
    * 100
)

print(f"Qwen2-VL-7B : {qwen_acc:.2f}%")
print(f"GPT-4o-mini : {gpt_acc:.2f}%")

print("\n💾 已輸出 final_matched_results.csv")