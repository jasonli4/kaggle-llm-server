# Client reference

[Deployment guide](README.md) · Use the HTTPS URL from Cell 6 instead of the placeholder. Set LLM_API_KEY privately for SDK and curl examples. The CLI also supports a hidden prompt. Disable streaming on Quick Tunnels.

## Connecting your client

The server speaks the **OpenAI API protocol**. Use any compatible client:

**Open WebUI**
```
Settings → Connections → OpenAI API
URL: https://xxxx.trycloudflare.com/v1
Key: your own LLM_API_KEY
```

**Chatbox / LM Studio / any client**
```
API Host : https://xxxx.trycloudflare.com
Model    : huihui-qwen3.8-27b-abliterated
```

**Python (openai SDK)**
```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key=os.environ["LLM_API_KEY"],
)
response = client.chat.completions.create(
    model="huihui-qwen3.8-27b-abliterated",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

**chat.py — included CLI client (text + images)**

Its default model alias is `huihui-qwen3.8-27b-abliterated`, matching the server. Use `--model` only if you change `MODEL_ALIAS`.

```bash
# Install
pip install openai

# Direct answers (fast)
python chat.py --url https://xxxx.trycloudflare.com

# Thinking mode (step-by-step reasoning, slower)
python chat.py --url https://xxxx.trycloudflare.com --thinking
```

Commands during conversation:
```
/image path/to/photo.jpg   → send an image with your next message
/clear                     → reset conversation history
/history                   → show current conversation
/exit                      → quit
```

**With an image (multimodal) — Python**

Requires `ENABLE_VISION = True` and the matching Huihui projector.

```python
import os
import base64

with open("photo.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

response = client.chat.completions.create(
    model="huihui-qwen3.8-27b-abliterated",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]
    }],
)
```

---

## Thinking mode

Huihui Qwen3.8 27B is a **hybrid reasoning model** — it can either answer directly or think step-by-step before answering. The CLI sends `chat_template_kwargs.enable_thinking` **per request**. No server restart is needed to switch.

### How it works

Reasoning fields and their presentation depend on the llama.cpp version and parser. `chat.py` uses non-streaming replies by default; use `--stream` only where SSE is supported. For longer reasoning tasks, increase `--max-tokens` (the CLI default is `2048`).

The mode is passed as an extra parameter in the request body: `chat_template_kwargs`.

### With chat.py

```bash
python chat.py --url https://xxxx.trycloudflare.com             # direct
python chat.py --url https://xxxx.trycloudflare.com --thinking  # thinking
```

### With the OpenAI Python SDK

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://xxxx.trycloudflare.com/v1", api_key=os.environ["LLM_API_KEY"])

# Direct mode
response = client.chat.completions.create(
    model="huihui-qwen3.8-27b-abliterated",
    messages=[{"role": "user", "content": "Your question"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    temperature=0.7,
    top_p=0.8,
)

# Thinking mode
response = client.chat.completions.create(
    model="huihui-qwen3.8-27b-abliterated",
    messages=[{"role": "user", "content": "Your question"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    temperature=1.0,   # starting value; tune for your workload
    top_p=0.95,
)
```

### With LangChain

```python
import os
from langchain_openai import ChatOpenAI

# Direct mode
llm = ChatOpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key=os.environ["LLM_API_KEY"],
    model="huihui-qwen3.8-27b-abliterated",
    temperature=0.7,
    model_kwargs={
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "top_p": 0.8,
    },
)

# Thinking mode
llm_thinking = ChatOpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key=os.environ["LLM_API_KEY"],
    model="huihui-qwen3.8-27b-abliterated",
    temperature=1.0,
    model_kwargs={
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        "top_p": 0.95,
    },
)
```

### With curl

```bash
# Direct mode
curl -H "Authorization: Bearer $LLM_API_KEY" https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "huihui-qwen3.8-27b-abliterated",
    "temperature": 0.7,
    "top_p": 0.8,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Thinking mode
curl -H "Authorization: Bearer $LLM_API_KEY" https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "huihui-qwen3.8-27b-abliterated",
    "temperature": 1.0,
    "top_p": 0.95,
    "chat_template_kwargs": {"enable_thinking": true},
    "messages": [{"role": "user", "content": "Solve this step by step..."}]
  }'
```

### Starting parameters per mode

| Parameter | Direct mode | Thinking mode |
|---|---|---|
| `temperature` | `0.7` | `1.0` |
| `top_p` | `0.8` | `0.95` |
| `enable_thinking` | `false` | `true` |

> These sampling settings are starting defaults, not validated recommendations for this Huihui quantization. Client values override server defaults.

---
