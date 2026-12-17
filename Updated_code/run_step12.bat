@echo off
REM Step 12 - R1.5 / R2.2: split integrity, leakage by training source, patient status and near-duplicate audit.
REM Analysis only: no GPU, no retraining, splits and published results are read, never changed.
REM Run from the (torch_oct) environment.
REM   run_step12.bat          -> self-test (synthetic, regression tests T1-T7, ~2 min) + CHECK
REM                              (paths, counts, per-image result completeness and seed provenance)
REM   run_step12.bat audit    -> CHECK + full AUDIT (outputs in eval_R1_5_R2_2 only)
REM After visual review: save duplicate_review_decisions.csv (from duplicate_review_TEMPLATE.csv) in eval_R1_5_R2_2
REM and run "run_step12.bat audit" again; every run is appended to duplicate_review_audit_trail.csv.
cd /d "C:\Users\Asus\Python code\Mamm\Yolo8"
set OMP_NUM_THREADS=4
python -c "import cv2,sys; v=cv2.__version__; print('OpenCV', v); sys.exit(0 if v.startswith('4.13') else 1)" || (echo WRONG ENVIRONMENT: activate torch_oct first & goto fail)
if /i "%1"=="audit" goto audit
echo [1/2] self-test (synthetic images and results)
python -u step12_split_leakage_audit.py --selftest || goto fail
echo [2/2] check
python -u step12_split_leakage_audit.py --check || goto fail
echo CHECK finished. Full audit: run_step12.bat audit
pause
exit /b 0
:audit
python -u step12_split_leakage_audit.py --audit || goto fail
echo DONE - zip and send the folder eval_R1_5_R2_2 (including review_sheets)
pause
exit /b 0
:fail
echo STOPPED - send me the last lines above
pause
exit /b 1
