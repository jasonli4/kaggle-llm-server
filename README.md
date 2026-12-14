# 在 Kaggle Notebook 上运行 Qwen 27B

用 llama.cpp 在 Kaggle GPU 上运行 Huihui Qwen3.8 27B GGUF，支持文本和可选图片输入。
**运行到 Cell 5c，即可在 Notebook 内多轮对话、上传图片和切换深度思考。** 默认不启动 Cloudflare，不需要域名或自备证书。

[内嵌聊天](#在-notebook-里聊天) · [首次部署](#首次部署) · [远程访问](#远程访问) · [故障排查](#故障排查) · [Python、图片、LangChain 和 curl 示例](CLIENTS.md)

| 你现在的情况 | 从哪里开始 |
|---|---|
| 从零开始 | 先运行 **1b** 编译，再运行 **2**。编号 1 只是可选缓存。 |
| 已有自己的新版 `llama-cpp-bin` | 直接进入第 3 步，挂载它。 |
| 新版 5b 已返回模型回复 | 保持当前会话，直接粘贴 [Cell5c.py](Cell5c.py)。 |
| 旧版已经能返回 `/health` 200 | 不要混跑新旧 Cell。先完成当前任务，下次会话整体导入新版。旧版没有 API 鉴权，勿直接公开。 |

## 在 Notebook 里聊天

**已通过 Cell 5b？不用重新下载权重或重启 GPU。** 保持 `TUNNEL_MODE = "off"`，不要运行 Cell 6。

1. **已有会话**：打开 [Cell5c.py](Cell5c.py)，点击 GitHub 右上角的复制文件内容按钮。在 Kaggle 的 **5b 下方**点击 **+ Code**，粘贴全部代码，按 Shift + Enter。如果曾添加过命令行版 5c，直接替换它即可。不要在终端单独运行这个文件，它复用前面定义的变量。
2. **首次使用**：按下方[首次部署](#首次部署)顺序执行到 5b。新版 [2_run_server.ipynb](2_run_server.ipynb) 已内置 5c，直接运行一次即可，无需额外上传 Python 文件。
3. 在 **Qwen · 对话** 面板输入问题，点 **发送**。输入框支持换行。等待整条回复显示后再追问；每次只提交一个请求。不要每问一句就重新执行 5c。

| 操作 | 怎么用 | 如何确认 |
|---|---|---|
| 多轮对话 | 先发“我在学 Python，请记住这个主题”，再发“给我出一道入门题” | 第二问包含上一次问答；界面和内存最多保留最近 6 轮。 |
| 上传图片 | 点击 **上传图片**，等缩略图出现，填问题或直接发送 | 不填文字时默认描述图片。可追问“左边是什么？”，发送前可点 **移除图片**。 |
| 深度思考 | 发送前开启 **深度思考**，再次点击关闭 | 本轮显示模式标记。开启时传入 `enable_thinking=True`，生成上限从 1024 提至 4096 tokens；只展示最终答复，具体效果取决于模型模板。 |
| 清空对话 | 点击 **清空对话** | 清掉当前界面消息、上下文、草稿与待发图；不会卸载模型，也不会删除已保存的 Notebook 版本。 |

**图片与隐私**：一条消息一张 JPG、PNG 或 WebP，最多 8 MiB、2000 万像素。图片进入 Kaggle 内核内存，自动缩至最长边 1280 像素以内，以 JPEG 发给本会话的回环接口。图片会随保留的历史一起发送。多图或长文可能在 6 轮前就用完上下文。不要上传敏感图片；分享前请清空对话和单元输出，检查是否保存了控件状态。

**常见问题**

- **上传按钮显示“纯文本”**：检查 Cell 1 的 `ENABLE_VISION=True`，确认加载匹配的 `mmproj-model-bf16.gguf`。若启动时未加载，先停止旧服务，再按部署顺序重新加载模型，仅重跑 5c 不会补上视觉组件。
- **缺少 ipywidgets 或 Pillow**：在独立单元执行 `%pip install "ipywidgets>=7.7,<9" "Pillow>=9"`，然后重跑 5c。若只显示 VBox 字样或控件无响应，请确认当前是可交互的编辑会话，而不是静态预览；若前端不支持控件，使用下文单轮代码。重新执行 5c 会清空本面板会话。
- **请求失败**：本轮草稿保留，不写入历史。先检查 5b；长对话可清空后缩短问题，或关闭深度思考。内核结束时聊天记录不会自动恢复。
- **结束使用**：用 Cell 7 的 STOP 开关停止进程，再结束 GPU 会话。运行本面板无需外部客户端、隧道或域名。

## 首次部署

### 1. 准备文件、账号和运行环境

1. 在 GitHub 选择 **Code → Download ZIP** 并解压，保留三个 `.ipynb` 和 `chat.py`。每个 Notebook 分别导入，不要把整个 ZIP 当作数据集。
2. 登录 [Kaggle Code](https://www.kaggle.com/code)，创建 **New Notebook**。从 **File → Import Notebook** 上传指定文件；不同界面也可能显示为 Upload。保持 Notebook 私有。
3. 在侧栏 **Session options / Settings** 打开 Internet。确认账户可选 GPU、剩余额度、磁盘和会话时限。看不到选项时，先检查账户验证及当前资源可用性。
4. 记录自己的 Kaggle 用户名（不是显示名，也不一定是 GitHub 用户名）。1 和 1b 需要 Kaggle CLI 能创建私有数据集。在上传前可用独立单元运行 `!kaggle datasets list --mine` 验证。若未认证，按 [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) 的账户认证说明配置。不要把凭据写进代码、输出或仓库。
5. 本教程使用交互式会话。保存文件不等于保留运行中的 GPU 进程。只在平台规则和账户额度允许的范围内运行。

### 2. 首次编译推理引擎（以后可复用）

导入 [1b_setup_llama.ipynb](1b_setup_llama.ipynb)，启用 T4 GPU 和 Internet。

1. 在配置单元把 `KAGGLE_USERNAME = ""` 改成你的用户名，保留 `DATASET_SLUG = "llama-cpp-bin"`。
2. 依次执行配置、编译、收集二进制与共享库、上传四个代码单元。编译失败时先看第一条构建错误，不要跳过失败单元。
3. 看到 `Dataset ready` 后，打开 **Your Datasets** 核对私有数据集里有 `llama-server`、`llama-cli`、`llama-mtmd-cli`、动态库及版本信息。待数据集可挂载后结束这个编译会话。
4. 以后升级 llama.cpp 时重新执行 1b，再在推理 Notebook 中选新版本。不要挂载来源不明的二进制文件。

**可选：缓存模型，减少重复下载。** 在另一个 Notebook 导入 [1_setup_dataset.ipynb](1_setup_dataset.ipynb)，开启 Internet，无需为下载专门分配 GPU。在配置单元填用户名，顺序运行安装、配置、下载、大小校验、上传。看到 `huihui-qwen38-27b-gguf` 私有数据集后再进入下一步。若空间紧张，优先挂载此数据集。

### 3. 启动新的推理 Notebook

导入 [2_run_server.ipynb](2_run_server.ipynb)，选择 **GPU T4 ×2**（如可用），打开 Internet。点击 **Add Input / Add Data → Your Datasets**：

- 必选：自己的 `llama-cpp-bin`，选择最新可用版本。
- 可选：自己的 `huihui-qwen38-27b-gguf`。未挂载时默认从 [固定模型版本](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF/tree/c4b90228246aef7ecc6cb2be9d80575a911a0f3a) 下载。权重 16.55 GB，视觉组件约 0.93 GB，另留缓存与安装空间。

在 Cell 1 修改已有配置行，不要在下载结束后才追加设置：

| 参数 | 建议 |
|---|---|
| `KAGGLE_USERNAME` | 输入唯一可留空；若有多个同名文件，填用户名并移除旧挂载。 |
| `DOWNLOAD_IF_MISSING` | 默认 True。已挂载模型可改 False，防止意外重复下载。 |
| `ENABLE_VISION` | 纯文本用 False，省去视觉组件；图片输入用 True。 |
| `CTX_SIZE` | 默认 16384，显存不足先降至 8192。训练上下文不是本次分配值。 |
| `N_GPU_LAYERS` | 默认 "auto"，采用按层拆分和单并发。单张 T4 不一定能完全容纳模型。 |
| `TUNNEL_MODE` | 首次建议 "off"；若明确需要远程访问，先阅读下方配置。 |

### 4. 逐格运行，确认第一次对话

| Cell | 做什么 | 成功标志 |
|---|---|---|
| 1 | 查找二进制和模型，必要时下载 | Configuration validated，路径与选择相符 |
| 2 | 核对 GPU | 显示预期显卡和空闲显存 |
| 2b | 新进程实测加载 CUDA 12，缺失才安装 | CUDA Runtime setup completed |
| 3 | 复制程序与共享库，执行版本检查 | 显示版本、动态库数量及路径 |
| 4 | 准备 API 鉴权 | 显示访问模式，不打印密钥 |
| 5 | 监听 127.0.0.1:8080，等待模型加载 | Server is ready |
| 5b | 检查健康、模型 ID、聊天接口拒绝匿名请求且接受有效密钥，再发送一条真实对话 | 出现非空的“模型回复” |
| 5c | 内嵌聊天 | 出现对话面板，直接发送问题 |
| 6 | 可选远程连接 | 默认跳过；开启时显示已注册的 URL |
| 7 | 单次状态检查或停止 | 默认只查看，不阻塞继续聊天 |

**无控件备用方式**：如果 5c 无法显示，在 5b 之后新建一个代码单元，改下面的提问试用：

```python
def ask(question):
    r = requests.post(BASE + "/v1/chat/completions", headers=AUTH, timeout=180,
        json={"model": MODEL_ALIAS, "stream": False, "max_tokens": 512,
              "chat_template_kwargs": {"enable_thinking": False},
              "messages": [{"role": "user", "content": question}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

print(ask("请用三句话解释什么是量化模型。"))
```

这是单轮示例，不会自动保存历史。用完后将 Cell 7 的 `STOP` 改为 True，单独执行并改回 False；再结束 Kaggle Session 释放 GPU。不要把 STOP=True 保存为下次默认值。

## 远程访问

> 本节仅供自有或明确允许托管推理服务的环境参考。Kaggle 免费计算请保持 off，直接使用 5c，不要用来托管对外 LLM 端点。参见 [Kaggle 平台说明](https://www.kaggle.com/discussions/product-feedback/766456)。

只在自己有权限且平台允许的环境中启用。模型默认绑定回环地址，公网 URL 不是密码。Cloudflare 负责浏览器侧 HTTPS；请求经第三方网络转发，请勿提交敏感资料。

### 共同准备

1. 在自己的电脑运行 `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`，把结果保存在密码管理器。这是自建模型专用密钥，不是 Kaggle、OpenAI 或 Cloudflare 凭据。
2. 在推理 Notebook 的 **Add-ons → Secrets** 添加 `LLM_API_KEY`，填入上一步的值并授权当前 Notebook。不要公开日志或保存带密钥的输出。
3. 在 Cell 1 选择下面一种模式。若新版已经以 off 启动，先用 Cell 7 停止，改回 STOP=False；在同一内核中单独给 `TUNNEL_MODE` 和必要的 `PUBLIC_HOST` 赋新值，然后依次重跑 4、5、5b、6。需重启服务以加载新密钥，不需要重新下载模型。

### A. 临时测试：Quick Tunnel

设 `TUNNEL_MODE = "quick"`。无需自己的域名。Cell 6 会在需要时下载安装 cloudflared，等到出现地址和注册日志后显示临时 URL。地址可能变化；不支持 SSE，使用默认非流式客户端。详见 [Quick Tunnels 限制](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)。

### B. 固定域名：远程管理的 Named Tunnel

1. 在 Cloudflare 账户中准备已接入的自有域名。在 Tunnels 页面创建 Cloudflared 类型的远程管理隧道。
2. 添加已发布应用路由，例如 `ai.example.com`，服务选择 HTTP，地址填 `127.0.0.1:8080`。若修改过 PORT，两边保持一致。
3. 将连接器的 **Tunnel token** 单独存入 Kaggle Secrets 的 `TUNNEL_TOKEN`，授权该 Notebook。不要复制整条安装命令，也不要将此 token 发给聊天客户端。
4. 设 `TUNNEL_MODE = "named"` 和 `PUBLIC_HOST = "ai.example.com"`，换成你的真实主机名，不含 https 或路径。启动后从客户端验证。固定域名不会让 Kaggle 永久在线。参考 [Cloudflare 运行参数](https://developers.cloudflare.com/tunnel/advanced/run-parameters/)。

### 从 Mac 或其他电脑连接

在项目根目录用 Python 3.10+ 执行，替换 URL 为自己在 Cell 6 得到的地址：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install openai
python chat.py --url https://your-host.example.com
```

按隐藏提示输入 **LLM_API_KEY**。看到模型名后发送一句话，收到回答才说明端到端可用。
客户端支持 `/image 图片路径`、`/clear`、`/history`、`/exit` 和启动选项 `--thinking`。仅在支持 SSE 的链路使用 `--stream`。其他 OpenAI 兼容客户端填 `https://你的域名/v1`、相同 API Key 和模型 ID `huihui-qwen3.8-27b-abliterated`。

## 故障排查

**旧版 5b 报“未确认匿名请求会被拒绝”**：若当前会话已运行本版项目的 Cell 4、5，仅替换 5b 整个代码单元并重新执行，不必重启模型。新检查直接比较聊天接口的匿名与带密钥结果。匿名 2xx 意味着推理未受保护，请勿开启公网；用 Cell 7 停止服务，核对密钥配置后依次运行 4、5、5b。若仍为 2xx，检查二进制是否支持 LLAMA_API_KEY，必要时用 1b 重建。其他异常状态不视为鉴权成功。不要分享密钥。

| 现象 | 下一步 |
|---|---|
| 安装 CUDA 看起来不动 | 2b 每 10 秒报告等待状态，最长 600 秒。检查 Internet、剩余磁盘和 pip 输出。pip show 只说明包已登记，以新进程实际加载为准。 |
| nvidia-smi 显示 CUDA 13，程序需要 .so.12 | 驱动支持版本与用户态库不同。先运行 2b；若二进制需要其他主版本，按 1b 重新编译匹配环境。 |
| 只剩 3.86 GB | 无法从头再下载完整权重。先看是否已挂载或已下载，不要删除正在使用的文件。 |
| GPU 有显存占用但利用率 0% | 可能在等待请求；用 5b 验证。若 503，检查加载进度；进程退出则检查 /tmp/llama-server.log。 |
| 显存不足 | 停止后降低 CTX_SIZE，关闭视觉或减少 GPU 层数。不要重复启动第二个模型。 |
| 429 / [10000] Tunnelstore request failed | 本次临时隧道申请被限流，不是 CUDA 故障。遵守 Retry-After（如有），不要循环重试。继续本地对话，稍后单独重跑 6。 |
| 进程 Z / 退出码 1 | 已退出，并非已连接。Cell 6 检查 poll()，每次保留独立日志。在私有单元中用 `print(Path(tunnel_log).read_text()[-1500:])` 查看，分享前先脱敏。 |
| 401/403 | 检查客户端与服务使用的 LLM_API_KEY 是否一致；不要用 none。5b 匿名 POST /v1/chat/completions 应为 401/403，同一请求带有效密钥应为 200。模型列表可读不代表能匿名推理。 |
| 502 或固定域名无法访问 | 先测 5b，再核对隧道注册、域名路由、HTTP 协议及端口。进程存在不代表外部可达。 |

开发者先在虚拟环境运行 `python3 -m pip install -r requirements-ui.txt`，再在项目根目录运行 `python3 -m unittest discover -s tests -v`。离线测试不下载模型，不代表完成 GPU 或公网验收。

## Licenses

The [Huihui model repository](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF/blob/c4b90228246aef7ecc6cb2be9d80575a911a0f3a/README.md) declares **Apache-2.0** for the weights. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) is **MIT** licensed; the binary dataset uses that metadata. Project code: **MIT**, as declared by this README.
