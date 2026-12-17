@echo off
REM Step 12 final run: archive run 2, install the author-confirmed decisions, re-run the audit, verify independently.
REM Nothing outside eval_R1_5_R2_2 (and its archive copy) is written; no model is run; published results are only read.
REM Put duplicate_review_decisions.csv (final) and, optionally, duplicate_review_decisions_PROPOSED.csv in the code folder.
cd /d "C:\Users\Asus\Python code\Mamm\Yolo8"
set "EV=D:\PhD\sable maam proposal 2025\Paper 2 Yolo8\eval_R1_5_R2_2"
python -c "import cv2,sys; v=cv2.__version__; print('OpenCV', v); sys.exit(0 if v.startswith('4.13') else 1)" || (echo WRONG ENVIRONMENT: activate torch_oct first & goto fail)
if not exist "duplicate_review_decisions.csv" (echo MISSING: duplicate_review_decisions.csv in the code folder & goto fail)
if not exist "step12_verify_final.py" (echo MISSING: step12_verify_final.py in the code folder & goto fail)
if not exist "%EV%" (echo MISSING: %EV% & goto fail)
echo [1/4] archive run-2 outputs (once)
if not exist "%EV%_run2_archive" (xcopy "%EV%" "%EV%_run2_archive\" /E /I /Q /Y >nul || goto fail) else (echo archive already exists - kept unchanged)
echo [2/4] keep earlier decision files, install the final decisions
if exist "%EV%\duplicate_review_decisions.csv" if not exist "%EV%\duplicate_review_decisions_run2_used.csv" copy /Y "%EV%\duplicate_review_decisions.csv" "%EV%\duplicate_review_decisions_run2_used.csv" >nul
if exist "duplicate_review_decisions_PROPOSED.csv" copy /Y "duplicate_review_decisions_PROPOSED.csv" "%EV%\duplicate_review_decisions_PROPOSED.csv" >nul
copy /Y "duplicate_review_decisions.csv" "%EV%\duplicate_review_decisions.csv" >nul || goto fail
echo [3/4] audit (about 30 min; the audit trail is appended, not overwritten)
python -u step12_split_leakage_audit.py --audit || goto fail
echo [4/4] independent verification
python -u step12_verify_final.py || goto fail
echo DONE - send AUDIT_REPORT.txt, step12_final_verification.txt, audit_log.txt and duplicate_review_audit_trail.csv
pause
exit /b 0
:fail
echo STOPPED - send me the last lines above
pause
exit /b 1
