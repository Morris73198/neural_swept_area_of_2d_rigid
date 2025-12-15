"""
訓練配置文件
請根據你的資料集位置修改 DATA_DIR
"""

# ===== 資料集配置 =====
DATA_DIR = '/dataset_hard_100'  # 修改這裡！指向你的 10,000 筆資料集目錄

# ===== 訓練超參數 =====
BATCH_SIZE = 16          # 批次大小（根據 GPU 記憶體調整）
LEARNING_RATE = 1e-4     # 學習率
NUM_EPOCHS = 100         # 訓練 epoch 數
TRAIN_RATIO = 0.7        # 訓練集比例（70% train, 15% val, 15% test）

# ===== GPU 配置 =====
USE_GPU = True           # 是否使用 GPU（如果有的話）
NUM_WORKERS = 4          # DataLoader 的 worker 數量

# ===== 儲存配置 =====
SAVE_DIR = 'training_output'  # 訓練輸出目錄
CHECKPOINT_FREQ = 10     # 每幾個 epoch 儲存 checkpoint
VIS_FREQ = 10            # 每幾個 epoch 視覺化一次

# ===== Loss 權重 =====
BCE_WEIGHT = 0.5         # Binary Cross Entropy 權重
DICE_WEIGHT = 0.5        # Dice Loss 權重