from flask import Flask, render_template, request
import os
import warnings

warnings.filterwarnings("ignore")

# 延迟导入signature模块
try:
    from processing import signature
except ImportError as e:
    print(f"Warning: Failed to import signature module: {e}")
    print("Signature detection feature will be disabled.")
    signature = None

from werkzeug.utils import secure_filename

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 最大 50MB

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# 全局错误处理器（只处理500错误）
@app.errorhandler(500)
def handle_500_error(e):
    """捕获500错误，防止应用崩溃"""
    import traceback
    error_msg = f"服务器内部错误: {str(e)}"
    error_trace = traceback.format_exc()
    print(f"500 Error: {error_msg}")
    print(f"Traceback: {error_trace}")
    
    # 如果是依赖问题，返回友好页面
    if "psutil" in str(e).lower() or "dependencies" in str(e).lower() or "not available" in str(e).lower():
        return render_template("signature_error.html", 
                             error_message=str(e),
                             document="",
                             active='signature'), 503
    
    # 其他错误返回简单错误信息
    return f"<h1>服务器错误</h1><p>{error_msg}</p>", 500


# ---------- 页面路由 ----------
@app.route('/')
def index():
    """首页直接跳转到签名检测页面"""
    return render_template('signature_page.html', active='signature')


@app.route('/signature_page')
def signature_page():
    """签名检测页面"""
    return render_template('signature_page.html', active='signature')


# ---------- 签名检测处理 ----------
@app.route('/signature', methods=['POST'])
def handle_signature():
    """处理签名检测请求"""
    if signature is None:
        return "签名检测功能不可用。请检查依赖是否正确安装。", 503
    
    document = request.files.get('document')
    
    if not document:
        return "未上传票据图像", 400
    
    document_filename = secure_filename(document.filename)
    document_path = os.path.join(app.config['UPLOAD_FOLDER'], document_filename)
    document.save(document_path)
    
    try:
        print(f"[DEBUG] 开始处理图片: {document_filename}")
        print(f"[DEBUG] 图片路径: {document_path}")
        
        # 运行签名检测和真假识别
        try:
            result = signature.run(document_path)
            print(f"[DEBUG] 检测完成，结果类型: {type(result)}")
        except Exception as run_error:
            print(f"[ERROR] signature.run() 失败: {run_error}")
            import traceback
            traceback.print_exc()
            raise  # 重新抛出，让下面的except处理
        
        if not result or 'result_image' not in result:
            raise ValueError("检测结果格式错误")
        
        result_image_name = os.path.basename(result['result_image'])
        
        # 准备传递给模板的数据
        template_data = {
            'document': document_filename,
            'result': result_image_name,
            'num_signatures': result.get('num_signatures', 0),
            'detections': result.get('detections', []),
            'active': 'signature'
        }
        
        # 如果有真假识别结果（支持多个签名）
        if result.get('authenticities') and len(result['authenticities']) > 0:
            # 传递所有签名的真伪识别结果
            template_data['authenticities'] = []
            for auth in result['authenticities']:
                auth_data = {
                    'is_genuine': auth.get('is_genuine', False),
                    'confidence': auth.get('confidence', 0),
                    'reason': auth.get('reason', ''),
                    'signature_index': auth.get('signature_index', 0),
                    'bbox': auth.get('bbox', [])
                }
                if 'crop_path' in auth:
                    auth_data['signature_crop'] = os.path.basename(auth['crop_path'])
                template_data['authenticities'].append(auth_data)
            
            # 为了向后兼容，保留第一个签名的结果
            if result.get('authenticity'):
                authenticity = result['authenticity']
                template_data['authenticity'] = {
                    'is_genuine': authenticity.get('is_genuine', False),
                    'confidence': authenticity.get('confidence', 0),
                    'reason': authenticity.get('reason', '')
                }
                if 'crop_path' in authenticity:
                    template_data['signature_crop'] = os.path.basename(authenticity['crop_path'])
        
        print("[DEBUG] 准备返回结果页面")
        return render_template("signature_result.html", **template_data)
    
    except RuntimeError as e:
        # 依赖缺失错误，返回友好的错误页面
        error_msg = str(e)
        print(f"RuntimeError: {error_msg}")
        if "not available" in error_msg.lower() or "dependencies" in error_msg.lower():
            return render_template("signature_error.html", 
                                 error_message=error_msg,
                                 document=document_filename,
                                 active='signature'), 503
        else:
            return render_template("signature_error.html", 
                               error_message=error_msg,
                               document=document_filename,
                               active='signature'), 500
    except Exception as e:
        import traceback
        error_msg = f"处理失败: {str(e)}"
        error_trace = traceback.format_exc()
        print(f"Exception: {error_msg}")
        print(f"Traceback: {error_trace}")
        # 返回错误页面而不是直接返回文本
        return render_template("signature_error.html", 
                             error_message=error_msg,
                             document=document_filename,
                             active='signature'), 500


if __name__ == '__main__':
    print("=" * 60)
    print("启动票据签名检测系统")
    print("=" * 60)
    print(f"应用运行在: http://127.0.0.1:5000")
    if signature is None:
        print("signature模块未加载，签名检测功能不可用")
        print("   请检查依赖是否正确安装")
    else:
        print("signature模块已加载")
        # 尝试初始化检测器，检查模型是否可用
        try:
            detector = signature.get_detector()
            if detector is None:
                print("⚠ 警告: 检测器初始化失败")
            elif detector.detect_model is None:
                print("⚠ 警告: 检测模型未加载，请检查:")
                print("   1. 模型文件是否存在")
                print("   2. 模型路径是否正确")
                print("   3. 是否有模块冲突（前端/ultralytics vs ultralytics-8.3.100）")
            else:
                print("检测模型已加载")
        except Exception as e:
            print(f" 检测器初始化异常: {e}")
    print("=" * 60)
    print()
    app.run(debug=True, port=5000, use_reloader=False)
