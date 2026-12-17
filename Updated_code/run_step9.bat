@echo off
REM Step 9 - sham-inpainting sensitivity analysis (R1.4 / R2.4). Reads eval_NCCF_control, never writes to it.
REM Stage 1: run_step9.bat        -> self-test + sham images + QC sheets, then STOP for a visual check
REM Stage 2: run_step9.bat full   -> inference C/S/D + step8 QC gate + sham gate + C/D reproduction gate + analysis
cd /d "C:\Users\Asus\Python code\Mamm\Yolo8"
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OUTDIR=D:\PhD\sable maam proposal 2025\Paper 2 Yolo8\eval_NCCF_sham
if /i "%1"=="full" goto full
echo [1/2] self-test (synthetic data)
python -u step9_nccf_sham_control.py --selftest || goto fail
echo [2/2] sham images + automatic marker verification + QC sheets (no inference)
python -u step9_nccf_sham_control.py --qc-only || goto fail
echo.
echo ===== VISUAL CHECK =====
echo Open "%OUTDIR%\sham_qc_sheet_*.jpg"
echo   column 2: magenta = real caliper mask, cyan = sham mask (rotated 45 deg)
echo   column 3: sham image - the caliper markers must still be fully visible
echo Then run:  run_step9.bat full
pause
exit /b 0
:full
echo Full run: 3 seeds x 3 conditions (C, S, D)
python -u step9_nccf_sham_control.py || goto fail
echo DONE - send SUMMARY_sham.txt and the CSV files from eval_NCCF_sham (sham\, qc\ and vis\ are optional)
pause
exit /b 0
:fail
echo STOPPED - read the last lines above (a gate may have stopped the run on purpose) and send them to me
pause
exit /b 1
