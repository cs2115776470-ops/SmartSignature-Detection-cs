import os
import sys
import cv2
import numpy as np
from pathlib import Path
import torch

ultralytics_path = Path(__file__).parent.parent.parent / "ultralytics-8.3.100"
current_dir = Path(__file__).parent.parent
local_ultralytics = current_dir / "ultralytics"

if local_ultralytics.exists():
    if str(current_dir) in sys.path:
        sys.path.remove(str(current_dir))

if str(ultralytics_path) in sys.path:
    sys.path.remove(str(ultralytics_path))
sys.path.insert(0, str(ultralytics_path))

if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

try:
    from config import MODEL_CONFIG, get_detection_model_path
    USE_CONFIG = True
except ImportError:
    USE_CONFIG = False
    MODEL_CONFIG = None

# 延迟导入，避免在模块加载时就出错
YOLO = None
SignatureVerifier = None

def _import_ultralytics():
    """延迟导入ultralytics相关模块"""
    global YOLO, SignatureVerifier
    
    current_dir_in_path = str(current_dir) in sys.path
    if current_dir_in_path:
        sys.path.remove(str(current_dir))
    
    try:
        if YOLO is None:
            try:
                from ultralytics import YOLO as YOLO_class
                YOLO = YOLO_class
                import ultralytics
                if '前端/ultralytics' in str(ultralytics.__file__) and 'ultralytics-8.3.100' not in str(ultralytics.__file__):
                    raise RuntimeError("使用了错误的ultralytics模块，这会导致A2C2f等自定义类找不到")
            except ImportError as e:
                error_msg = f"Failed to import YOLO: {e}\n"
                error_msg += "This might be due to missing dependencies. Try:\n"
                error_msg += "  pip install --upgrade psutil\n"
                error_msg += "  pip install --upgrade ultralytics"
                print(error_msg)
                return False
    finally:
        if current_dir_in_path and str(current_dir) not in sys.path:
            sys.path.insert(0, str(current_dir))

    if SignatureVerifier is None and YOLO is not None:
        try:
            if str(ultralytics_path) not in sys.path:
                sys.path.insert(0, str(ultralytics_path))
            
            signature_inference_file = ultralytics_path / "signature_inference.py"
            if not signature_inference_file.exists():
                raise ImportError(f"signature_inference.py not found at {signature_inference_file}")
            
            current_dir_in_path_for_verifier = str(current_dir) in sys.path
            if current_dir_in_path_for_verifier:
                sys.path.remove(str(current_dir))
            
            try:
                from signature_inference import SignatureVerifier as SignatureVerifier_class
                SignatureVerifier = SignatureVerifier_class
            finally:
                if current_dir_in_path_for_verifier and str(current_dir) not in sys.path:
                    sys.path.insert(0, str(current_dir))
        except ImportError:
            pass
    
    return True

_yolo_available = _import_ultralytics()


class SignatureDetector:
    """签名检测和真伪识别类"""
    
    def __init__(self):
        """初始化检测器和验证器"""
        global SignatureVerifier
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if SignatureVerifier is None and YOLO is not None:
            try:
                if str(ultralytics_path) not in sys.path:
                    sys.path.insert(0, str(ultralytics_path))
                
                signature_inference_file = ultralytics_path / "signature_inference.py"
                
                if signature_inference_file.exists():
                    current_dir_in_path_for_verifier = str(current_dir) in sys.path
                    if current_dir_in_path_for_verifier:
                        sys.path.remove(str(current_dir))
                    
                    try:
                        from signature_inference import SignatureVerifier as SignatureVerifier_class
                        SignatureVerifier = SignatureVerifier_class
                    finally:
                        if current_dir_in_path_for_verifier and str(current_dir) not in sys.path:
                            sys.path.insert(0, str(current_dir))
            except Exception:
                pass
        
        self.detect_model = None
        self.verifier = None
        self.signature_class_idx = 0
        self.filter_by_class = False
        
        if _yolo_available and YOLO is not None:
            try:
                if USE_CONFIG and MODEL_CONFIG:
                    detection_path = get_detection_model_path()
                    if detection_path:
                        if not detection_path.exists():
                            raise FileNotFoundError(f"检测模型文件不存在: {detection_path}")
                        
                        file_size_mb = detection_path.stat().st_size / (1024 * 1024)
                        if file_size_mb < 1:
                            raise ValueError(f"模型文件太小({file_size_mb:.2f} MB)，可能已损坏")
                        
                        current_dir_in_path = str(current_dir) in sys.path
                        if current_dir_in_path:
                            sys.path.remove(str(current_dir))
                        
                        if str(ultralytics_path) in sys.path:
                            sys.path.remove(str(ultralytics_path))
                        sys.path.insert(0, str(ultralytics_path))
                        
                        modules_to_remove = [key for key in sys.modules.keys() if key.startswith('ultralytics')]
                        for module_name in modules_to_remove:
                            del sys.modules[module_name]
                        
                        import site
                        original_sys_path = sys.path.copy()
                        system_paths = [p for p in sys.path if 'site-packages' in p and 'ultralytics' in p.lower()]
                        for path in system_paths:
                            if path in sys.path:
                                sys.path.remove(path)
                        
                        try:
                            from ultralytics import YOLO as YOLO_class
                            import ultralytics
                            if 'ultralytics-8.3.100' not in str(ultralytics.__file__):
                                raise RuntimeError("无法使用ultralytics-8.3.100下的模块，请检查路径配置")
                            
                            from ultralytics.nn.modules import conv
                            if 'ultralytics-8.3.100' not in str(conv.__file__):
                                raise RuntimeError("conv模块路径不正确")
                            
                            if not hasattr(conv, 'SEAttention'):
                                raise RuntimeError("SEAttention类不存在，请检查ultralytics-8.3.100下的conv.py")
                            
                            self.detect_model = YOLO_class(str(detection_path))
                        finally:
                            sys.path = original_sys_path
                            if current_dir_in_path and str(current_dir) not in sys.path:
                                sys.path.insert(0, str(current_dir))
                        
                        if hasattr(self.detect_model, 'model'):
                            if hasattr(self.detect_model, 'names'):
                                num_classes = len(self.detect_model.names) if isinstance(self.detect_model.names, (dict, list)) else 0
                                
                                if isinstance(self.detect_model.names, dict):
                                    if num_classes == 80:
                                        raise ValueError("加载了错误的模型（COCO预训练模型），请检查模型路径和文件")
                                
                                if isinstance(self.detect_model.names, dict):
                                    self.signature_class_idx = None
                                    for idx, name in self.detect_model.names.items():
                                        if name.lower() in ['signature', '签名']:
                                            self.signature_class_idx = int(idx)
                                            break
                                    if self.signature_class_idx is None:
                                        self.signature_class_idx = 0
                                else:
                                    try:
                                        self.signature_class_idx = self.detect_model.names.index('signature')
                                    except (ValueError, AttributeError):
                                        self.signature_class_idx = 0
                            else:
                                self.signature_class_idx = 0
                    else:
                        raise FileNotFoundError("检测模型文件不存在，请检查config.py中的路径配置")
                else:
                    raise RuntimeError("配置文件不可用，请检查config.py")
        
                if USE_CONFIG and MODEL_CONFIG and SignatureVerifier is not None:
                    verification_path = MODEL_CONFIG.get("verification_checkpoint")
                    backup_path = MODEL_CONFIG.get("verification_checkpoint_backup")
                    model_config = MODEL_CONFIG.get("model_config")
                    embed_dim = MODEL_CONFIG.get("embed_dim", 256)
                    
                    if verification_path and verification_path.exists():
                        checkpoint_path = verification_path
                    elif backup_path and backup_path.exists():
                        checkpoint_path = backup_path
                    else:
                        checkpoint_path = None
                    
                    if checkpoint_path and model_config and model_config.exists():
                        try:
                            current_dir_in_path = str(current_dir) in sys.path
                            if current_dir_in_path:
                                sys.path.remove(str(current_dir))
                            
                            if str(ultralytics_path) in sys.path:
                                sys.path.remove(str(ultralytics_path))
                            sys.path.insert(0, str(ultralytics_path))
                            
                            try:
                                self.verifier = SignatureVerifier(
                                    checkpoint_path=str(checkpoint_path),
                                    model_config_path=str(model_config),
                                    embed_dim=embed_dim,
                                    device=self.device
                                )
                            finally:
                                if current_dir_in_path and str(current_dir) not in sys.path:
                                    sys.path.insert(0, str(current_dir))
                        except Exception:
                            self.verifier = None
            except Exception:
                self.detect_model = None
                self.verifier = None
    
    def detect_signatures(self, image_path, conf_threshold=0.1):
        """
        检测图像中的签名位置
        
        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值
            
        Returns:
            tuple: (结果图像路径, 检测结果列表)
        """
        if not self.detect_model:
            raise RuntimeError("Detection model not available")
        
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        results = self.detect_model.predict(
            source=str(image_path),
            conf=conf_threshold,
            save=False,
            verbose=False
        )
        
        img_with_boxes = img.copy()
        detections = []
        
        if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            h, w = img.shape[:2]
            valid_detections = []
            
            for i in range(len(boxes)):
                box = boxes.xyxy[i].cpu().numpy()
                conf = boxes.conf[i].cpu().numpy()
                cls = int(boxes.cls[i].cpu().numpy())
                
                if self.filter_by_class and cls != self.signature_class_idx:
                    continue
                
                x1, y1, x2, y2 = map(int, box)
                width = x2 - x1
                height = y2 - y1
                area = width * height
                aspect_ratio = width / height if height > 0 else 0
                
                min_area = 50
                max_area_ratio = 0.8
                min_aspect_ratio = 0.1
                max_aspect_ratio = 20.0
                min_conf_for_small = 0.01
                
                is_valid = True
                
                if conf < min_conf_for_small and area < min_area * 2:
                    is_valid = False
                
                if area < min_area or area > (h * w * max_area_ratio):
                    is_valid = False
                
                if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
                    is_valid = False
                
                if is_valid:
                    valid_detections.append({
                        'box': box,
                        'conf': conf,
                        'cls': cls,
                        'area': area,
                        'aspect_ratio': aspect_ratio
                    })
            
            for idx, det in enumerate(valid_detections):
                x1, y1, x2, y2 = map(int, det['box'])
                conf = det['conf']
                
                color = (0, 255, 0)
                cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), color, 2)
                
                label = f"Signature {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img_with_boxes, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), color, -1)
                cv2.putText(img_with_boxes, label, (x1, y1 - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(conf),
                    'class': det['cls']
                })
        else:
            thresholds_to_try = [0.03, 0.01, 0.005]
            for lower_threshold in thresholds_to_try:
                if conf_threshold > lower_threshold:
                    result_path, detections = self.detect_signatures(image_path, conf_threshold=lower_threshold)
                    if len(detections) > 0:
                        return result_path, detections
        
        result_dir = Path("static/results")
        result_dir.mkdir(parents=True, exist_ok=True)
        result_path = result_dir / f"detected_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(result_path), img_with_boxes)
        
        return str(result_path), detections
    
    def analyze_signature_authenticity(self, signature_crop_path):
        """
        分析签名真伪
        
        Args:
            signature_crop_path: 裁剪的签名图像路径
            
        Returns:
            dict: 包含is_genuine, confidence, reason等字段
        """
        if self.verifier is not None:
            try:
                return self._analyze_with_deep_model(signature_crop_path)
            except Exception:
                return self._analyze_with_statistics(signature_crop_path)
        else:
            return self._analyze_with_statistics(signature_crop_path)
    
    def _analyze_with_deep_model(self, signature_crop_path):
        """使用深度学习模型进行真伪判断"""
        import torch
        import torch.nn.functional as F
        
        try:
            img_check = cv2.imread(str(signature_crop_path))
            if img_check is None:
                return {
                    'is_genuine': False,
                    'confidence': 0.0,
                    'reason': '无法读取签名图像文件',
                    'method': 'deep_learning'
                }
            
            gray_check = cv2.cvtColor(img_check, cv2.COLOR_BGR2GRAY)
            h, w = gray_check.shape
            
            pixel_std = np.std(gray_check)
            black_pixel_ratio = np.sum(gray_check < 50) / (h * w)
            _, binary_check = cv2.threshold(gray_check, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            non_blank_ratio = np.sum(binary_check < 250) / (h * w)
            edges = cv2.Canny(gray_check, 50, 150)
            edge_density = np.sum(edges > 0) / (h * w)
            area = h * w
            
            is_extreme_black = black_pixel_ratio > 0.80
            is_large_black = (area > 20000) and (black_pixel_ratio > 0.60)
            is_medium_large_black = (area > 30000) and (black_pixel_ratio > 0.50)
            is_black_low_edge = (black_pixel_ratio > 0.70) and (edge_density < 0.01)
            is_large_low_edge = (area > 20000) and (edge_density < 0.01)
            is_blank = pixel_std < 3
            is_no_content = non_blank_ratio < 0.01
            
            is_invalid = (is_extreme_black or is_large_black or is_medium_large_black or 
                         is_black_low_edge or is_large_low_edge or 
                         (is_blank and is_no_content))
            
            if is_invalid:
                if is_extreme_black:
                    invalid_type = "极端黑框"
                    invalid_detail = f"黑色像素比例={black_pixel_ratio:.2%}（>80%）"
                    return {
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'检测到{invalid_type}：{invalid_detail}，区域面积={area}像素({h}x{w})，像素标准差={pixel_std:.1f}，边缘密度={edge_density:.4f}。该区域为极端黑框，不包含有效签名内容，判定为非签名区域。',
                        'method': 'deep_learning',
                        'features': {
                            'area': int(area),
                            'pixel_std': float(pixel_std),
                            'black_pixel_ratio': float(black_pixel_ratio),
                            'edge_density': float(edge_density),
                            'invalid_type': invalid_type
                        }
                    }
                elif is_large_black:
                    invalid_type = "大面积黑框"
                    invalid_detail = f"区域面积={area}像素({h}x{w})，黑色像素比例={black_pixel_ratio:.2%}（>60%）"
                    return {
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'检测到{invalid_type}：{invalid_detail}，像素标准差={pixel_std:.1f}，边缘密度={edge_density:.4f}。该区域为大面积黑框，不包含有效签名内容，判定为非签名区域。',
                        'method': 'deep_learning',
                        'features': {
                            'area': int(area),
                            'pixel_std': float(pixel_std),
                            'black_pixel_ratio': float(black_pixel_ratio),
                            'edge_density': float(edge_density),
                            'invalid_type': invalid_type
                        }
                    }
                elif is_medium_large_black:
                    invalid_type = "中等面积黑框"
                    invalid_detail = f"区域面积={area}像素({h}x{w})，黑色像素比例={black_pixel_ratio:.2%}（>50%）"
                    return {
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'检测到{invalid_type}：{invalid_detail}，像素标准差={pixel_std:.1f}，边缘密度={edge_density:.4f}。该区域为中等面积黑框，不包含有效签名内容，判定为非签名区域。',
                        'method': 'deep_learning',
                        'features': {
                            'area': int(area),
                            'pixel_std': float(pixel_std),
                            'black_pixel_ratio': float(black_pixel_ratio),
                            'edge_density': float(edge_density),
                            'invalid_type': invalid_type
                        }
                    }
                elif is_black_low_edge:
                    invalid_type = "高黑比例低边缘区域"
                    invalid_detail = f"黑色像素比例={black_pixel_ratio:.2%}（>70%），边缘密度={edge_density:.4f}（<1%）"
                    return {
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'检测到{invalid_type}：{invalid_detail}，区域面积={area}像素({h}x{w})，像素标准差={pixel_std:.1f}。该区域黑色占比高但边缘特征极少，不包含有效签名内容，判定为非签名区域。',
                        'method': 'deep_learning',
                        'features': {
                            'area': int(area),
                            'pixel_std': float(pixel_std),
                            'black_pixel_ratio': float(black_pixel_ratio),
                            'edge_density': float(edge_density),
                            'invalid_type': invalid_type
                        }
                    }
                elif is_large_low_edge:
                    invalid_type = "大面积低边缘区域"
                    invalid_detail = f"区域面积={area}像素({h}x{w})，边缘密度={edge_density:.4f}（<1%）"
                    return {
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'检测到{invalid_type}：{invalid_detail}，像素标准差={pixel_std:.1f}，黑色像素比例={black_pixel_ratio:.2%}。该区域面积大但边缘特征极少，不包含有效签名内容，判定为非签名区域。',
                        'method': 'deep_learning',
                        'features': {
                            'area': int(area),
                            'pixel_std': float(pixel_std),
                            'black_pixel_ratio': float(black_pixel_ratio),
                            'edge_density': float(edge_density),
                            'invalid_type': invalid_type
                        }
                    }
                elif is_blank and is_no_content:
                    invalid_type = "极端无效区域"
                    invalid_detail = f"像素标准差={pixel_std:.1f}，非空白比例={non_blank_ratio:.2%}，边缘密度={edge_density:.4f}"
                    return {
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'检测到{invalid_type}：{invalid_detail}，区域面积={area}像素({h}x{w})。该区域几乎没有任何内容，判定为非签名区域。',
                        'method': 'deep_learning',
                        'features': {
                            'area': int(area),
                            'pixel_std': float(pixel_std),
                            'black_pixel_ratio': float(black_pixel_ratio),
                            'non_blank_ratio': float(non_blank_ratio),
                            'edge_density': float(edge_density),
                            'invalid_type': invalid_type
                        }
                    }
            
            with torch.no_grad():
                img_tensor = self.verifier._preprocess_image(signature_crop_path, img_size=416)
                model_obj = self.verifier.model.model.model if hasattr(self.verifier.model.model, "model") else self.verifier.model.model
                feat = self.verifier._extract_features_batch(img_tensor, model_obj)
                
                if feat.dim() == 4:
                    emb_raw = torch.mean(feat.view(feat.size(0), feat.size(1), -1), dim=2)
                elif feat.dim() == 3:
                    emb_raw = torch.mean(feat.view(feat.size(0), feat.size(1), -1), dim=2)
                else:
                    emb_raw = feat.view(-1, feat.size(-1))
                
                if emb_raw.dim() == 1:
                    emb_raw = emb_raw.unsqueeze(0)
                
                embed_dim_input = emb_raw.size(-1)
                if not hasattr(self.verifier, "embed_proj") or self.verifier.embed_proj.in_features != embed_dim_input:
                    if hasattr(self.verifier, "embed_proj"):
                        del self.verifier.embed_proj
                    import torch.nn as nn
                    self.verifier.embed_proj = nn.Linear(embed_dim_input, self.verifier.embed_dim).to(self.verifier.device)
                
                embedding = F.normalize(self.verifier.embed_proj(emb_raw), p=2, dim=1)
                embedding_np = embedding.cpu().numpy().flatten()
            
            embedding_norm = np.linalg.norm(embedding_np)
            embedding_std = np.std(embedding_np)
            embedding_mean = np.mean(np.abs(embedding_np))
            non_zero_ratio = np.sum(np.abs(embedding_np) > 0.01) / len(embedding_np)
            embedding_variance = np.var(embedding_np)
            embedding_max = np.max(np.abs(embedding_np))
            embedding_min = np.min(np.abs(embedding_np))
            embedding_range = embedding_max - embedding_min
            
            hist, _ = np.histogram(np.abs(embedding_np), bins=20)
            hist = hist + 1e-10
            hist = hist / np.sum(hist)
            embedding_entropy = -np.sum(hist * np.log2(hist))
            sparse_ratio = np.sum(np.abs(embedding_np) < 0.01) / len(embedding_np)
            
            # 计算得分
            score = 0.0
            reasons = []
            
            if 0.95 < embedding_norm < 1.05:
                score += 0.1
                reasons.append("嵌入向量归一化正常")
            else:
                reasons.append(f"嵌入向量归一化异常(范数={embedding_norm:.3f})")
            
            if 0.04 < embedding_std < 0.15:
                score += 0.2
                reasons.append(f"嵌入向量分布合理(标准差={embedding_std:.4f})")
            elif embedding_std < 0.04:
                reasons.append(f"嵌入向量分布过于均匀(标准差={embedding_std:.4f})，可能为无效区域")
            else:
                reasons.append(f"嵌入向量分布异常(标准差={embedding_std:.4f})")
            
            if embedding_entropy > 3.5:
                score += 0.25
                reasons.append(f"嵌入向量特征分布丰富(熵={embedding_entropy:.2f})")
            elif embedding_entropy < 2.5:
                score += 0.0
                reasons.append(f"嵌入向量特征分布过于简单(熵={embedding_entropy:.2f})，可能为无效或伪造")
            else:
                score += 0.15
                reasons.append(f"嵌入向量特征分布一般(熵={embedding_entropy:.2f})")
            
            if embedding_range > 0.3:
                score += 0.2
                reasons.append(f"嵌入向量特征范围大(范围={embedding_range:.3f})")
            elif embedding_range < 0.15:
                score += 0.0
                reasons.append(f"嵌入向量特征范围小(范围={embedding_range:.3f})，可能为无效区域")
            else:
                score += 0.1
                reasons.append(f"嵌入向量特征范围中等(范围={embedding_range:.3f})")
            
            if 0.1 < sparse_ratio < 0.3:
                score += 0.15
                reasons.append(f"嵌入向量稀疏性适中(稀疏比例={sparse_ratio:.2%})")
            elif sparse_ratio > 0.5:
                score += 0.0
                reasons.append(f"嵌入向量过于稀疏(稀疏比例={sparse_ratio:.2%})，可能为无效区域")
            else:
                score += 0.1
                reasons.append(f"嵌入向量稀疏性一般(稀疏比例={sparse_ratio:.2%})")
            
            if embedding_variance > 0.003:
                score += 0.1
                reasons.append(f"嵌入向量方差较大(方差={embedding_variance:.6f})")
            else:
                reasons.append(f"嵌入向量方差较小(方差={embedding_variance:.6f})，特征变化不足")
            
            # 判断真伪
            is_genuine = score >= 0.6
            confidence = min(1.0, max(0.0, score))
            
            if score < 0.6:
                reasons.append("综合判断为疑似伪造签名")
            else:
                reasons.append("综合判断为真实签名")
            
            return {
                'is_genuine': is_genuine,
                'confidence': confidence,
                'reason': '; '.join(reasons),
                'method': 'deep_learning',
                'features': {
                    'embedding_norm': float(embedding_norm),
                    'embedding_std': float(embedding_std),
                    'embedding_variance': float(embedding_variance),
                    'embedding_mean': float(embedding_mean),
                    'embedding_max': float(embedding_max),
                    'embedding_min': float(embedding_min),
                    'embedding_range': float(embedding_range),
                    'embedding_entropy': float(embedding_entropy),
                    'sparse_ratio': float(sparse_ratio),
                    'non_zero_ratio': float(non_zero_ratio),
                    'score': float(score)
                }
            }
        except Exception as e:
            raise
    
    def _analyze_with_statistics(self, signature_crop_path):
        
        img = cv2.imread(str(signature_crop_path))
        if img is None:
            return {'is_genuine': False, 'confidence': 0.0, 'reason': '无法读取签名图像'}
        
        # 转换为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 特征分析
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        stroke_variation = np.std(gray)
        
        signature_pixels = np.sum(binary < 128)
        total_pixels = binary.shape[0] * binary.shape[1]
        signature_ratio = signature_pixels / total_pixels if total_pixels > 0 else 0
        
        kernel_size = 5
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_variance = np.mean((gray.astype(np.float32) - local_mean) ** 2)
        
        score = 0.0
        reasons = []
        
        if edge_density > 0.1:
            score += 0.3
            reasons.append(f"边缘复杂度正常(边缘密度={edge_density:.4f})")
        else:
            reasons.append(f"边缘过于简单(边缘密度={edge_density:.4f})，可能为伪造")
        
        if stroke_variation > 30:
            score += 0.3
            reasons.append(f"笔触变化丰富(标准差={stroke_variation:.1f})")
        else:
            reasons.append(f"笔触变化不足(标准差={stroke_variation:.1f})，可能为打印或描摹")
        
        if 0.05 < signature_ratio < 0.5:
            score += 0.2
            reasons.append(f"签名区域占比合理(占比={signature_ratio:.2%})")
        else:
            reasons.append(f"签名区域占比异常(占比={signature_ratio:.2%})")
        
        if local_variance > 500:
            score += 0.2
            reasons.append(f"局部特征变化明显(局部方差={local_variance:.1f})")
        else:
            reasons.append(f"局部特征过于均匀(局部方差={local_variance:.1f})，可能为复制")
        
        is_genuine = score >= 0.6
        confidence = min(1.0, max(0.0, score))
        
        return {
            'is_genuine': is_genuine,
            'confidence': confidence,
            'reason': '; '.join(reasons),
            'method': 'statistics',
            'features': {
                'edge_density': float(edge_density),
                'stroke_variation': float(stroke_variation),
                'signature_ratio': float(signature_ratio),
                'local_variance': float(local_variance),
                'score': float(score)
            }
        }
    
    def detect_and_verify(self, document_path, reference_signature_path=None, threshold=0.015, conf_threshold=None):
        
        # 检查YOLO是否可用
        if not _yolo_available or self.detect_model is None:
            raise RuntimeError(
                "Detection model not available. Please install dependencies:\n"
                "  pip uninstall psutil -y\n"
                "  pip install psutil\n"
                "  pip install --upgrade ultralytics"
            )
        
        # 获取检测阈值（平衡检测率和误检率）
        if conf_threshold is None:
            if USE_CONFIG and MODEL_CONFIG:
                conf_threshold = MODEL_CONFIG.get("detection_conf_threshold", 0.2)
            else:
                conf_threshold = 0.2
        
        # 检测签名位置
        result_path, detections = self.detect_signatures(document_path, conf_threshold)
        
        result = {
            'result_image': result_path,
            'detections': detections,
            'num_signatures': len(detections),
            'authenticity': None,
            'authenticities': []
        }
        
        # 如果有检测到签名，对所有签名进行真伪识别
        if len(detections) > 0:
            img = cv2.imread(str(document_path))
            h, w = img.shape[:2]
            
            for idx, detection in enumerate(detections):
                try:
                    x1, y1, x2, y2 = detection['bbox']
                    
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(w, int(x2)), min(h, int(y2))
                    
                    if x2 <= x1 or y2 <= y1:
                        result['authenticities'].append({
                            'is_genuine': False,
                            'confidence': 0.0,
                            'reason': f'检测框坐标无效: ({x1},{y1},{x2},{y2})',
                            'signature_index': idx + 1,
                            'bbox': detection['bbox']
                        })
                        continue
                    
                    signature_crop = img[y1:y2, x1:x2]
                    
                    if signature_crop.size == 0:
                        result['authenticities'].append({
                            'is_genuine': False,
                            'confidence': 0.0,
                            'reason': '无法裁剪签名区域（区域为空）',
                            'signature_index': idx + 1,
                            'bbox': detection['bbox']
                        })
                        continue
                    
                    crop_path = Path("static/results") / f"signature_crop_{Path(document_path).stem}_{idx+1}.jpg"
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(crop_path), signature_crop)
                    
                    authenticity_result = self.analyze_signature_authenticity(str(crop_path))
                    authenticity_result['crop_path'] = str(crop_path)
                    authenticity_result['signature_index'] = idx + 1
                    authenticity_result['bbox'] = detection['bbox']
                    
                    result['authenticities'].append(authenticity_result)
                    
                except Exception as e:
                    result['authenticities'].append({
                        'is_genuine': False,
                        'confidence': 0.0,
                        'reason': f'分析失败: {str(e)}',
                        'signature_index': idx + 1,
                        'bbox': detection['bbox']
                    })
            
            # 为了向后兼容，保留第一个签名的结果
            if len(result['authenticities']) > 0:
                result['authenticity'] = result['authenticities'][0]
        else:
            result['authenticity'] = {
                'is_genuine': False, 
                'confidence': 0.0, 
                'reason': '未检测到签名位置，无法进行真伪分析'
            }
        
        return result


# 全局检测器实例
_detector = None


def get_detector():
    """获取全局检测器实例（延迟初始化）"""
    global _detector
    if _detector is None:
        try:
            _detector = SignatureDetector()
        except Exception:
            try:
                _detector = SignatureDetector.__new__(SignatureDetector)
                _detector._yolo_available = False
                _detector.detect_model = None
                _detector.verifier = None
                _detector.device = "cpu"
            except Exception:
                return None
    return _detector


def run(document_path, reference_signature_path=None, threshold=0.015):
    
    detector = get_detector()
    if detector is None:
        raise RuntimeError(
            "Detection model not available. Please install dependencies:\n"
            "  pip uninstall psutil -y\n"
            "  pip install psutil\n"
            "  pip install --upgrade ultralytics"
        )
    if not hasattr(detector, '_yolo_available') or not detector._yolo_available:
        if not _yolo_available:
            raise RuntimeError(
                "Detection model not available. Please install dependencies:\n"
                "  pip uninstall psutil -y\n"
                "  pip install psutil\n"
                "  pip install --upgrade ultralytics"
            )
    return detector.detect_and_verify(document_path, reference_signature_path, threshold)


# 全局验证器实例（用于签名对比）
_verifier = None

def get_verifier():
    """获取全局验证器实例（使用epoch_100.pt）"""
    global _verifier
    if _verifier is None:
        if not _yolo_available or SignatureVerifier is None:
            raise RuntimeError(
                "SignatureVerifier not available. Please install dependencies:\n"
                "  pip install --upgrade psutil\n"
                "  pip install --upgrade ultralytics"
            )
        
        try:
            if USE_CONFIG and MODEL_CONFIG:
                # 优先使用epoch_100.pt（用户指定的模型）
                verification_path = MODEL_CONFIG.get("verification_checkpoint_backup")  # epoch_100.pt
                if not verification_path or not verification_path.exists():
                    # 如果epoch_100.pt不存在，尝试train49best.pt
                    verification_path = MODEL_CONFIG.get("verification_checkpoint")
                
                model_config = MODEL_CONFIG.get("model_config")
                embed_dim = MODEL_CONFIG.get("embed_dim", 256)
                
                if verification_path and verification_path.exists() and model_config and model_config.exists():
                    _verifier = SignatureVerifier(
                        checkpoint_path=str(verification_path),
                        model_config_path=str(model_config),
                        embed_dim=embed_dim,
                        device="cuda" if torch.cuda.is_available() else "cpu"
                    )
                else:
                    raise RuntimeError(f"验证模型文件不存在: {verification_path}")
            else:
                raise RuntimeError("配置文件不可用")
        except Exception as e:
            raise RuntimeError(f"无法加载验证模型: {e}")
    
    return _verifier


def verify_signatures(reference_path, test_path, threshold=0.015):
    
    verifier = get_verifier()
    
    if USE_CONFIG and MODEL_CONFIG:
        threshold = MODEL_CONFIG.get("verification_threshold", threshold)
    
    try:
        result = verifier.verify(
            img1_path=reference_path,
            img2_path=test_path,
            threshold=threshold,
            img_size=416
        )
        
        # 转换结果格式
        # is_match=True 表示是同一人（真实），is_match=False 表示不是同一人（伪造）
        return {
            'is_match': result['is_match'],  # True=真实, False=伪造
            'is_genuine': result['is_match'],  # 为了与前端兼容
            'distance': result['distance'],
            'confidence': result['confidence'],
            'threshold': result['threshold'],
            'reason': f"签名距离={result['distance']:.4f}，阈值={result['threshold']:.4f}。" + 
                     ("距离小于阈值，判定为真实签名（同一人）。" if result['is_match'] else 
                      "距离大于阈值，判定为伪造签名（非同一人）。")
        }
        except Exception as e:
            raise
