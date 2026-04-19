@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
call E:\anaconda3\Scripts\activate.bat monai
cd /d E:\claude\nvidia-medical-ai\projects\chest-xray-report\classifier
python benchmark.py %*
