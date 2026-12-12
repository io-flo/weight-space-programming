import os, re
def fw_key():
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z~]", "", open(os.path.expanduser("~/.config/fireworks/api_key")).read()).strip()
BASE_URL = "https://api.fireworks.ai/training/v1/serverless"
MODEL = "accounts/fireworks/models/glm-5p3-flash"
