from tensorrt_llm.models import MODEL_MAP
phi_models = [k for k in MODEL_MAP if "phi" in k.lower()]
print("Phi models:", phi_models)

# Check if Phi3 is supported
try:
    from tensorrt_llm.models import Phi3ForCausalLM
    print("Phi3ForCausalLM: OK")
except ImportError as e:
    print(f"Phi3ForCausalLM: {e}")

# Check trtllm-build supports --model_type phi3
import subprocess, json
result = subprocess.run(["trtllm-build", "--help"], capture_output=True, text=True)
if "phi3" in result.stdout.lower() or "phi3" in result.stderr.lower():
    print("trtllm-build phi3: mentioned in help")
else:
    print("trtllm-build: phi3 not in help text, checking auto-detect...")
