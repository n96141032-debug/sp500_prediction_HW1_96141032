import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# 設定繪圖風格
sns.set_theme(style="whitegrid")

def main():
    print("開始執行 S&P 500 股價預測專案...")
    
    # ==========================================
    # 1. 資料獲取
    # ==========================================
    symbol = '^GSPC'
    print(f"1. 正在從 yfinance 下載 {symbol} 歷史資料...")
    # 設定 end='2026-01-01' 以確保能涵蓋到 2025-12-31 的資料
    df = yf.download(symbol, start='2021-01-01', end='2026-01-01')
    
    # 處理 yfinance 可能回傳的多層次欄位 (MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    # 保留必要欄位
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    
    # ==========================================
    # 2. 特徵工程與前處理
    # ==========================================
    print("2. 進行特徵工程與前處理...")
    # 建立技術指標與滑動特徵
    df['SMA_5'] = df['Close'].rolling(window=5).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility_5'] = df['Daily_Return'].rolling(window=5).std()
    
    # 定義目標變數：預測「隔天」的收盤價
    df['Target'] = df['Close'].shift(-1)
    
    # 移除因為 rolling 和 shift 所產生的 NaN 空值
    df = df.dropna()
    
    # 定義特徵列表
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_5', 'SMA_20', 'Daily_Return', 'Volatility_5']
    target = 'Target'
    
    # ==========================================
    # 3. 資料切割 (嚴格按照時間順序)
    # ==========================================
    print("3. 按時間順序切割資料 (無隨機打亂)...")
    df.index = pd.to_datetime(df.index)
    
    # 由於 datetime 取 index 時有可能包含 timezone 反應，為保險起見使用字串條件
    # Training Set: 2021-01-01 至 2024-12-31
    train_mask = (df.index >= '2021-01-01') & (df.index <= '2024-12-31')
    
    # Testing Set: 2025-01-01 至 2025-12-31
    test_mask = (df.index >= '2025-01-01') & (df.index <= '2025-12-31')
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target]
    
    X_test = df.loc[test_mask, features]
    y_test = df.loc[test_mask, target]
    
    print(f"訓練集資料筆數: {len(X_train)}")
    print(f"測試集資料筆數: {len(X_test)}")
    
    if len(X_test) == 0:
        print("警告：測試集沒有資料，可能是因為此程式在 2025 年初之前執行。將只繼續展示邏輯，可自行替換年份測試。")
        return
        
    # ==========================================
    # 4. 模型訓練
    # ==========================================
    print("4. 開始訓練模型...")
    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    print("  - Random Forest 訓練完成")
    
    # XGBoost
    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    print("  - XGBoost 訓練完成")
    
    # ==========================================
    # 5. 比較與評估
    # ==========================================
    print("5. 進行預測與評估...")
    rf_preds = rf_model.predict(X_test)
    xgb_preds = xgb_model.predict(X_test)
    
    rf_mse = mean_squared_error(y_test, rf_preds)
    xgb_mse = mean_squared_error(y_test, xgb_preds)
    
    print("\n" + "="*40)
    print("模型評估結果 (MSE - 均方誤差):")
    print(f"Random Forest MSE : {rf_mse:.2f}")
    print(f"XGBoost MSE       : {xgb_mse:.2f}")
    print("="*40 + "\n")
    
    # ==========================================
    # 6. 結果視覺化
    # ==========================================
    print("6. 產生視覺化折線圖...")
    plt.figure(figsize=(14, 7))
    
    plt.plot(y_test.index, y_test.values, label='Actual Price', color='#1f77b4', linewidth=2)
    plt.plot(y_test.index, rf_preds, label='Random Forest Predictions', color='#2ca02c', alpha=0.8, linestyle='--')
    plt.plot(y_test.index, xgb_preds, label='XGBoost Predictions', color='#d62728', alpha=0.8, linestyle='-.')
    
    plt.title('S&P 500 Price Prediction: Actual vs. Predicted (2025)', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 將圖表存為靜態圖片，以防部分開發環境無法顯示彈出視窗 (如 WSL, 遠端伺服器)
    output_png = "sp500_prediction_results.png"
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"\n✅ 發現因執行環境限制而無法直接彈出視窗，已預防性將折線圖自動儲存為：{output_png}")
    print(f"請您直接從左側檔案總管或資料夾開啟該 `{output_png}` 圖片確認結果！")
    
    import warnings
    # 忽略 matplotlib 因對非互動式後端呼叫 plt.show() 彈出的 UserWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        plt.show()

if __name__ == "__main__":
    main()
