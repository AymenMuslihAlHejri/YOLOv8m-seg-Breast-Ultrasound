@echo off
REM Step 8 - NCCF caliper control experiment (R1.4 / R2.4)
REM Stage 1: run_step8.bat qc     -> self-test + inpainting + QC files, then STOP for human review
REM Stage 2: run_step8.bat full   -> inference + reproduction gate + analysis (needs QC_APPROVED.txt)
cd /d "C:\Users\Asus\Python code\Mamm\Yolo8"
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OUTDIR=D:\PhD\sable maam proposal 2025\Paper 2 Yolo8\eval_NCCF_control
if /i "%1"=="full" goto full
:qc
echo [1/2] self-test (synthetic data, checks both gates)
python -u step8_nccf_caliper_control.py --selftest || goto fail
echo [2/2] inpainting + QC files (no inference)
python -u step8_nccf_caliper_control.py --qc-only || goto fail
echo.
echo ===== HUMAN REVIEW REQUIRED =====
echo Read   "%OUTDIR%\QC_INSTRUCTIONS.txt"
echo Review "%OUTDIR%\qc_sheet_*.jpg"
echo Fill   "%OUTDIR%\qc_review.csv"  (decision = ok or exclude for every row)
echo Create "%OUTDIR%\QC_APPROVED.txt" from QC_APPROVED_TEMPLATE.txt: lines "Reviewer: name" and "Date: YYYY-MM-DD"
echo Then run:  run_step8.bat full
pause
exit /b 0
:full
echo Full run: 3 seeds x 4 conditions, QC gate + reproduction gate
python -u step8_nccf_caliper_control.py || goto fail
echo DONE - send the folder eval_NCCF_control (inpainted\, qc\ and vis\ are optional)
pause
exit /b 0
:fail
echo STOPPED - read the last lines above (a gate may have stopped the run on purpose) and send them to me
pause
exit /b 1
