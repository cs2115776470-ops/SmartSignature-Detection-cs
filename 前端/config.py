"""
模型配置文件
配置签名检测和验证模型的路径
"""
from pathlib import Path

# 获取项目根目录
# __file__ = 前端/config.py
# parent = 前端
# parent.parent = 项目根目录
BASE_DIR = Path(__file__).parent.parent
ULTRALYTICS_DIR = BASE_DIR / "ultralytics-8.3.100"

# 模型配置
MODEL_CONFIG = {
    # 签名位置检测模型路径（支持多个路径，按优先级顺序）
    "detection_models": [
        ULTRALYTICS_DIR / "runs" / "detect" / "1109" / "train41best.pt",  # 用户指定的检测模型
        ULTRALYTICS_DIR / "runs" / "detect" / "train77" / "weights" / "best.pt",  # 备用路径1
        ULTRALYTICS_DIR / "runs" / "detect" / "train64" / "weights" / "best.pt",  # 备用路径2
    ],
    
    # 签名真伪验证模型路径
    "verification_checkpoint": ULTRALYTICS_DIR / "runs" / "signature_verification" / "train49best.pt",  # 主要验证模型
    "verification_checkpoint_backup": ULTRALYTICS_DIR / "runs" / "signature_verification" / "epoch_100.pt",  # 备用验证模型
    
    # 模型配置文件路径
    "model_config": ULTRALYTICS_DIR / "ultralytics" / "cfg" / "models" / "12" / "yolo12-senet.yaml",
    
    # 嵌入维度（必须与训练时使用的维度一致）
    "embed_dim": 256,
    
    # 检测置信度阈值
    # 注意：阈值太低会导致误检（将图形、文字识别为签名）
    # 建议范围：0.05-0.25（根据实际效果调整）
    "detection_conf_threshold": 0.05,  # 进一步降低阈值以提高检测率（调试用）
    
    # 验证阈值
    "verification_threshold": 0.015,
}


def get_detection_model_path():
    """
    获取可用的检测模型路径
    
    Returns:
        Path: 第一个存在的模型路径，如果都不存在则返回None
    """
    for model_path in MODEL_CONFIG["detection_models"]:
        if model_path.exists():
            return model_path
    return None

