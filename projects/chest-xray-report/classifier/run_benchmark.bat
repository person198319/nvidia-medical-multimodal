@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
call E:\anaconda3\Scripts\activate.bat monai
cd /d E:\claude\nvidia-medical-stack\projects\chest-xray-report\classifier
python benchmark.py %*
