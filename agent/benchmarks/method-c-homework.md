# 今晚功課 Method C 架構與實作清單

保留單一 PydanticAI Agent，先用 [TSP benchmark](tsp.json) 測試 LLM 的原生能力。根據實際失敗案例補上必要的 guidance，並讓模型操作與求解結果可核對。

## 直接依賴 LLM

| 能力 | 對應 OptiChat |
| --- | --- |
| Intent Understanding | Coordinator |
| Operation Identification | First Tool Calling |
| Tool Selection | Second Tool Calling |
| Index Identification | Index Extraction |
| Multiple Selection & Exclusion Understanding | Complex Guidance |
| Modification Understanding | Supplementary Guidance |
| Result Interpretation | Explainer |

先跑 benchmark。只有測到穩定重現的理解或填參數問題時，再針對該處補充 guidance。

## 使用 PydanticAI 提供的功能

| 功能 | 對應 OptiChat |
| --- | --- |
| Agent Loop | Workflow Orchestration |
| Native Tool Calling | First / Second Tool Calling |
| Tool Schema Generation | Syntax Guidance 的格式描述 |
| Argument Parsing | `fnArgsDecoder()` 的部分功能 |
| Type Validation | Argument Validation |
| Tool Dispatch | 呼叫已註冊的工具 |
| Validation Retry | 工具參數驗證重試 |
| Result Serialization | Technical Feedback 的序列化 |

PydanticAI 從型別與描述產生 schema，工具的名稱、型別和業務規則由我們定義。參數驗證重試與 API 503 重試分開處理。

## 自行實作與驗證清單

- **Tool Schema**：定義工具名稱、參數、型別、Enum 和描述。
- **Model Context**：提供 TSP 背景、站點和有向路段資訊。
- **Domain Validation**：驗證站點、路段、數值範圍和操作是否合法。
- **Backend Logic**：執行集合選取、排除、數值計算和模型修改。
- **Optimization Tools**：提供 Retrieval、Diagnosing、Sensitivity、What-if、Why-not 所需的操作。TSP 的 Sensitivity 可用指定幅度的 what-if 重求解，或在資訊不足時先澄清。
- **Structured Technical Feedback**：定義 `SolveResult`、`ModificationResult`，記錄實際套用的變更，並由 Python 計算新舊解差額。
- **Explainer Agent**：定義獨立的結果解釋 prompt 和輸入資料，以工具輸出為依據。執行架構仍可維持單一 Agent。
- **API Error Handling**：處理 503、timeout，設定 backoff 和 retry limit，並獨立記錄服務錯誤。
- **Benchmark Evaluation**：沿用共同題庫與參考答案，依 Answer Correctness 人工評分。保留工具呼叫和求解紀錄，API 錯誤另計。

## 建議優先順序

1. 先保留現有 Agent 的基準結果，再規範 solver 和情境比較的輸出。
2. 用 Q7 驗證兩筆有向路段變更是否一次正確套用，以及成本差額是否與 solver 一致。
3. 再用 Q1、Q2 驗證必走邊衝突診斷與最少解除限制的修復結果。
4. 重跑共同題，對照改善前後的人工分數與 API 失敗數。評分規則沿用 [Benchmark 計畫](plan-2026-12-09.md)。
