# 執行 Q1

安裝 `uv` 後，在專案目錄執行：

```sh
uv run --locked python ormodel/ormodel_q1.py
```

程式會用檔尾的示範資料求解，預期顯示 `Optimal solution found` 和 `obj: 3`。

## 執行 TSP 路線助理

在根目錄的 `.env` 或既有的 `optichat/OptiChat/.env` 設定 `GEMINI_API_KEY`。從專案根目錄執行：

```sh
uv run --locked --with streamlit==1.43.2 --with 'pydantic-ai-slim[google]==2.23.0' --with python-dotenv==1.0.1 python -m streamlit run agent/app.py --server.address 127.0.0.1
```

開啟終端顯示的本機網址。8 站點的原始巡迴耗時 `31`，可以輸入「只封閉 4 → 5，重新排路線」，觀察最短時間變為 `34`。說「假設」可以試算，側欄可重設示範。

側欄可切換「使用示範」或「上傳路網」。上傳模式可先下載 JSON 範例，再填入自己的資料。每筆 `roads` 代表一個方向，雙向通行要填兩筆。所有行車時間請使用同一單位。
