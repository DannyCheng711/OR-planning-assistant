# 執行 Q1

安裝 `uv` 後，在專案目錄執行：

```sh
uv run --locked python ormodel/ormodel_q1_1.py
uv run --locked python ormodel/ormodel_q1_2.py
uv run --locked python ormodel/ormodel_q1_3.py
```

程式會用檔尾的示範資料求解，預期顯示 `Optimal solution found` 和 `obj: 3`。

## 執行 TSP 路線助理

在根目錄的 `.env` 或既有的 `optichat/OptiChat/.env` 設定 `GEMINI_API_KEY`。從專案根目錄執行：

```sh
uv run --locked --with streamlit==1.43.2 --with 'pydantic-ai-slim[google]==2.23.0' --with python-dotenv==1.0.1 python -m streamlit run agent/app.py --server.address 127.0.0.1
```

開啟終端顯示的本機網址。8 站點的原始巡迴耗時 `31`，可以輸入「只封閉 4 → 5，重新排路線」，觀察最短時間變為 `34`。說「假設」可以試算，側欄可重設示範。

側欄可切換「使用示範」或「上傳路網」。上傳模式可先下載 JSON 範例，再填入自己的資料。每筆 `roads` 代表一個方向，雙向通行要填兩筆。所有行車時間請使用同一單位。

## 執行 TSP benchmark

```sh
uv run --locked --with 'pydantic-ai-slim[google]==2.23.0' --with python-dotenv==1.0.1 python -m agent.run_exp --run
```

每題使用獨立的測試情境，印出 `Question`、`Answer`、`Ground truth`。參考解由窮舉路線計算。只想列題可用 `python3 -m agent.run_exp agent/benchmarks/tsp.json`。

用 OptiChat 跑同一份題庫時，從專案根目錄執行：

```sh
uv run --locked --with streamlit==1.43.2 --with openai==1.66.5 \
  --with pyomo==6.9.1 --with python-dotenv==1.0.1 --with tiktoken==0.9.0 \
  --with gurobipy==14.0.0 python optichat/OptiChat/run_exp.py --tsp-benchmark
```

兩邊使用相同的 `GEMINI_MODEL`。OptiChat runner 可加 `--question Q4` 先跑單題，或加 `--check` 只驗證 Pyomo／Gurobi 的起始情境。
