@echo off
REM Script pour entraîner le SR Model 64→256

echo ========================================
echo TRAINING SR MODEL: 64x64 → 256x256
echo ========================================
echo.

cd src

REM Vérifier que le base model existe
if not exist "checkpoints_text\best_model.pt" (
    echo [ERREUR] Base model introuvable: checkpoints_text\best_model.pt
    echo Assurez-vous d'avoir entraîné le modèle 64x64 d'abord !
    pause
    exit /b 1
)

echo [OK] Base model trouvé
echo.
echo Démarrage de l'entraînement SR 64→256...
echo Durée estimée: 10-15 heures
echo.

python train_sr.py --stage 64to256

echo.
echo ========================================
echo Entraînement terminé!
echo ========================================
pause
