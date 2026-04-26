@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo 正在启动文件夹清理服务...
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo 未检测到 Python，请先安装 Python 并加入 PATH。
    pause
    exit /b 1
)

python "api_server.py"

echo.
echo 服务已退出，按任意键关闭窗口...
pause >nul
