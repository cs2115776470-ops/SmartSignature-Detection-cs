@echo off
echo ========================================
echo 修复签名检测系统依赖问题
echo ========================================
echo.

echo [1/5] 卸载有问题的包...
pip uninstall psutil -y
pip uninstall ultralytics -y
echo.

echo [2/5] 清理pip缓存...
pip cache purge
echo.

echo [3/5] 升级pip...
python -m pip install --upgrade pip
echo.

echo [4/5] 重新安装依赖包...
pip install --force-reinstall --no-cache-dir psutil
pip install --upgrade ultralytics
echo.

echo [5/5] 验证安装...
python -c "import psutil; print('✓ psutil OK, version:', psutil.__version__)"
python -c "import ultralytics; print('✓ ultralytics OK')"
echo.

echo ========================================
echo 修复完成！
echo 请重启应用以使用签名检测功能
echo ========================================
pause

