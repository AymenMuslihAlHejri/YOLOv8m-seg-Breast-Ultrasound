@echo off
REM Step 11 - R2.3 / R2.5 (inference only). Run from the (torch_oct) environment: OpenCV 4.13 = environment of the published results.
REM   run_step11.bat          -> self-test + path/weight check only
REM   run_step11.bat full     -> full run (gates: YOLO and U-Net baseline reproduction before the sweep)
REM   run_step11.bat timing   -> re-run only the interleaved timing (other results kept)
cd /d "C:\Users\Asus\Python code\Mamm\Yolo8"
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
python -c "import cv2,sys; v=cv2.__version__; print('OpenCV', v); sys.exit(0 if v.startswith('4.13') else 1)" || (echo WRONG ENVIRONMENT: activate torch_oct first & goto fail)
if /i "%1"=="full" goto full
if /i "%1"=="timing" goto timing
echo [1/2] self-test (synthetic, no GPU)
python -u step11_thresholds_polygons_timing.py --selftest || goto fail
echo [2/2] check
python -u step11_thresholds_polygons_timing.py --check || goto fail
echo CHECK finished. Full run: run_step11.bat full    Timing only: run_step11.bat timing
pause
exit /b 0
:full
python -u step11_thresholds_polygons_timing.py --full || goto fail
echo DONE - zip and send the folder eval_R2_3_R2_5
pause
exit /b 0
:timing
echo Timing only (about 10 min). Laptop on AC power, Windows power mode = Best performance, other GPU programs closed.
python -u step11_thresholds_polygons_timing.py --timing || goto fail
echo DONE - send timing_equal_batch.csv, timing_gpu_state.csv and timing_log.txt from eval_R2_3_R2_5
pause
exit /b 0
:fail
echo STOPPED - send me the last lines above
pause
exit /b 1
