@echo off
REM 用 trtexec 從 ONNX 建 INT8 engine（implicit calibration，不需 pycuda）
REM 執行：export_int8_trtexec.bat

set KMP_DUPLICATE_LIB_OK=TRUE
set ONNX_PATH=E:\claude\nvidia-medical-stack\models\exported\chest-xray-classifier\densenet121.onnx
set ENGINE_PATH=E:\claude\nvidia-medical-stack\models\exported\chest-xray-classifier\densenet121_int8.engine

echo Building INT8 engine with trtexec...
trtexec ^
  --onnx=%ONNX_PATH% ^
  --saveEngine=%ENGINE_PATH% ^
  --int8 ^
  --fp16 ^
  --minShapes=input:1x3x224x224 ^
  --optShapes=input:8x3x224x224 ^
  --maxShapes=input:32x3x224x224 ^
  --workspace=2048

echo Done: %ENGINE_PATH%
