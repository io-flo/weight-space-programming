# Connectivity check on the FREE serverless training tier: open a LoRA training client, report, and always delete the session.
import os, time
os.environ["FIREWORKS_TRAINING_TIER"] = "free"
from fireworks.training.sdk import FiretitanServiceClient
import fw_common
service = FiretitanServiceClient(api_key=fw_common.fw_key(), base_url=fw_common.BASE_URL)
print("default_training_tier:", service.default_training_tier)
t = time.time()
try:
    tc = service.create_lora_training_client(base_model=fw_common.MODEL, rank=8, training_tier="free")
    print(f"connected in {time.time()-t:.0f}s  session={service.training_session_id}  run={tc.run_id}")
    print("max_context_length:", service.max_context_length, " accelerator:", service.accelerator_type, service.accelerator_count)
finally:
    try: service.delete_training_session()
    except Exception as e: print("delete failed:", repr(e)[:200])
    service.close(); print("session deleted/closed")
