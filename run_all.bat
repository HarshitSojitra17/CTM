@echo off
echo ============================================================
echo   L2UWE + CTM Training and Evaluation Pipeline on UFO-120
echo ============================================================
echo.

echo [1/3] Training L2UWE on UFO-120...
echo ============================================================
python train_ufo120.py --config training_l2uwe.yml
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] L2UWE training failed!
    pause
    exit /b 1
)
echo.

echo [2/3] Training CTM on UFO-120...
echo ============================================================
python train_ufo120.py --config training_ctm.yml
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] CTM training failed!
    pause
    exit /b 1
)
echo.

echo [3/3] Evaluating both models on test set...
echo ============================================================
python evaluate_ufo120.py
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Evaluation failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Pipeline Complete!
echo   Checkpoints: ./checkpoints/UFO120_L2UWE/ and ./checkpoints/UFO120_CTM/
echo   Evaluation:  ./evaluation/UFO120/
echo ============================================================
pause
