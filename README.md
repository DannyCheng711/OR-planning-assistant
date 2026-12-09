# OR Planning Assistant

## 專案描述

以繁體中文互動的旅行推銷員問題（TSP）助理。透過 PydanticAI 與 Gemini 呼叫工具，使用 Pyomo 建模及 Gurobi 求解。支援查詢最佳巡迴、試算路段變更、分析行車時間的敏感度門檻，以及用 IIS 診斷無解。

## 啟動 UI

安裝 `uv` 後，在專案根目錄的 `.env` 設定 `GEMINI_API_KEY` 和 `GEMINI_MODEL`，再執行：

```sh
uv run --locked --with streamlit==1.43.2 python -m streamlit run agent/app.py --server.address 127.0.0.1
```

開啟 [http://127.0.0.1:8501](http://127.0.0.1:8501)，即可查看路網、查詢路段成本並自由對話。

## 執行 Benchmark

從專案根目錄執行以下指令，逐題印出 10 道中文題目的問題、回答和參考答案：

```sh
uv run --locked python -m agent.run_exp --run
```

省略 `--run` 只會列出題庫。若要用 OptiChat 跑同一份題庫，可執行：

```sh
uv run --locked --with streamlit==1.43.2 --with openai==1.66.5 \
  --with tiktoken==0.9.0 python optichat/OptiChat/run_exp.py --tsp-benchmark
```
