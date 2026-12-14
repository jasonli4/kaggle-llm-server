# Kaggle Chat UI · Cell 5c — paste the whole cell after 5b.
import base64
from html import escape
from io import BytesIO
import re

from IPython.display import display
import ipywidgets as W
from PIL import Image, ImageOps


def prepare_photo(value):
    # ipywidgets 7 maps filenames to records; 8 uses a tuple of records.
    record = next(iter(value.values())) if isinstance(value, dict) else value[0]
    data = record["content"]
    if len(data) > 8 * 1024**2:
        raise ValueError("图片超过 8 MiB，请压缩后再上传。")
    with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 20_000_000:
            raise ValueError("图片超过 2000 万像素，请先缩小。")
        im.thumbnail((1280, 1280))
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        out = BytesIO()
        rgb.save(out, "JPEG", quality=88)
        rgb.thumbnail((144, 96))
        small = BytesIO()
        rgb.save(small, "JPEG", quality=78)
        return tuple(base64.b64encode(b.getvalue()).decode("ascii") for b in (out, small))


class NotebookChat:
    def __init__(self):
        if BASE != f"http://127.0.0.1:{PORT}":
            raise ValueError("仅连接本 Notebook 的本地模型。")
        self.history, self.cards = [], []
        self.photo, self.busy = None, False
        self.vision = bool(ENABLE_VISION and MMPROJ_PATH)
        self.feed = W.HTML(layout=W.Layout(width="100%"))
        self.status = W.HTML()
        self.preview = W.HTML()
        self.prompt = W.Textarea(placeholder="输入问题，或上传一张图片…", rows=3,
                                 layout=W.Layout(width="auto", margin="8px"))
        self.send = W.Button(description="发送", icon="paper-plane",
                             layout=W.Layout(width="102px"))
        self.send.style.button_color = "#0f766e"
        self.send.button_style = "success"
        self.think = W.ToggleButton(description="深度思考", icon="lightbulb-o",
                                    layout=W.Layout(width="122px"))
        self.clear = W.Button(description="清空对话", icon="trash",
                              layout=W.Layout(width="116px"))
        self.remove = W.Button(description="移除图片", icon="times",
                               layout=W.Layout(width="112px", display="none"))
        self.upload_slot = W.Box()
        self.new_upload()
        self.send.on_click(self.submit)
        self.clear.on_click(self.reset)
        self.remove.on_click(self.discard)
        self.think.observe(self.toggle, names="value")
        header = W.HTML(
            '<div style="padding:16px 18px;background:#102f31;color:white;border-radius:14px 14px 0 0">'
            '<b style="font-size:18px">Qwen · 对话</b>'
            '<span style="float:right;color:#99f6e4">Notebook 内部</span>'
            f'<div style="margin-top:6px;color:#cbdedc;overflow-wrap:anywhere">{escape(MODEL_ALIAS)}'
            f' · {"图文" if self.vision else "纯文本"}</div></div>')
        tools = W.Box([self.upload_slot, self.think, self.clear, self.send],
                      layout=W.Layout(display="flex", flex_flow="row wrap",
                                      justify_content="space-between", padding="0 8px"))
        self.panel = W.VBox([header, self.feed, W.HBox([self.preview, self.remove]),
                             self.prompt, tools, self.status],
                            layout=W.Layout(width="100%", max_width="900px", margin="0 auto"))
        self.render()
        self.note("输入问题后点击发送。仅保留最近 6 轮。")

    def note(self, text, error=False):
        color = "#b42318" if error else "#375957"
        self.status.value = (f'<div style="color:{color};background:#eef6f5;padding:9px 14px;'
                             f'border-radius:10px">{escape(text)}</div>')

    def toggle(self, change):
        self.think.button_style = "info" if change["new"] else ""
        self.note("深度思考已开启，回复可能更慢。" if change["new"] else "已切换为直接回答。")

    def new_upload(self):
        old = getattr(self, "upload", None)
        self.upload = W.FileUpload(accept=".jpg,.jpeg,.png,.webp", multiple=False,
                                   description="上传图片" if self.vision else "纯文本",
                                   disabled=not self.vision, layout=W.Layout(width="140px"))
        self.upload.observe(self.attach, names="value")
        self.upload_slot.children = (self.upload,)
        if old is not None:
            old.unobserve(self.attach, names="value")
            old.close()

    def attach(self, change):
        if not change["new"] or self.busy or not self.vision:
            return
        try:
            self.photo = prepare_photo(change["new"])
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            self.discard()
            self.note(str(exc) if isinstance(exc, ValueError) else "无法读取图片，请用 JPG、PNG 或 WebP。", True)
            return
        self.preview.value = self.image_html(self.photo[1])
        self.remove.layout.display = ""
        self.note("图片待发送。可添加问题，也可直接发送。")

    def discard(self, _=None):
        self.photo = None
        self.preview.value = ""
        self.remove.layout.display = "none"
        self.new_upload()
        self.note("未附加图片。")

    @staticmethod
    def image_html(thumb):
        return f'<img alt="附件" style="border-radius:8px" src="data:image/jpeg;base64,{thumb}">' if thumb else ""

    def render(self, pending=None):
        blocks = []
        for q, thumb, a, thinking in self.cards + ([pending] if pending else []):
            blocks.append(
                '<div style="margin:12px 0 12px auto;width:fit-content;max-width:85%;'
                'background:#d7f3ec;padding:10px 15px;border-radius:16px 16px 3px 16px">'
                + self.image_html(thumb) + f'<div>{escape(q)}</div></div>'
                '<div style="color:#0f766e;font-size:12px;font-weight:bold">QWEN'
                + (' · 深度思考' if thinking else '') + '</div>'
                + f'<div style="padding:5px 0 16px">{escape(a)}</div>')
        body = "".join(blocks) or (
            '<div style="text-align:center;padding:54px 8px;color:#375957">'
            '<strong style="font-size:21px">今天想聊点什么？</strong>'
            '<div style="margin-top:10px">试试：用一个生活中的例子解释量化。</div></div>')
        self.feed.value = ('<div style="display:flex;flex-direction:column-reverse;overflow:auto;'
                           'max-height:480px;background:#f8fafb;color:#183436;padding:0 18px">'
                           '<div style="flex:none;white-space:pre-wrap;overflow-wrap:anywhere">'
                           + body + '</div></div>')

    def reset(self, _=None):
        if self.busy:
            return
        self.history.clear()
        self.cards.clear()
        self.prompt.value = ""
        self.discard()
        self.render()
        self.note("对话和待发送图片已清空。")

    def submit(self, _=None):
        if self.busy:
            return
        text = self.prompt.value.strip()
        if not text and not self.photo:
            self.note("请先输入问题或上传图片。", True)
            return
        text = text or "请用中文描述这张图片。"
        content, thumb = text, ""
        if self.photo:
            data, thumb = self.photo
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}]
        user = {"role": "user", "content": content}
        thinking = self.think.value
        self.busy = True
        for widget in (self.send, self.clear, self.remove, self.prompt, self.think, self.upload):
            widget.disabled = True
        self.render((text, thumb, "正在思考…" if thinking else "正在生成…", thinking))
        self.note("正在等待模型回复，请勿重复发送。")
        try:
            response = requests.post(BASE + "/v1/chat/completions", headers=AUTH,
                timeout=(5, 480 if thinking else 180), allow_redirects=False,
                json={"model": MODEL_ALIAS, "messages": self.history + [user],
                      "stream": False, "max_tokens": 4096 if thinking else 1024,
                      "chat_template_kwargs": {"enable_thinking": thinking}})
            if response.status_code != 200:
                hint = {400: "请缩短问题、清空过长上下文或检查视觉组件。",
                        401: "请检查 Cell 4、5 与 5b 的鉴权。",
                        403: "访问被拒绝，请核对 Cell 5b。",
                        503: "模型还未就绪，请稍后重试。"}
                self.note(f"HTTP {response.status_code} · " + hint.get(response.status_code, "请检查 Cell 5b。"), True)
                return
            choice = response.json()["choices"][0]
            answer = (choice["message"].get("content") or "").strip()
            answer = re.sub(r"<think>.*?(?:</think>|$)", "", answer, flags=re.S).strip()
            if not answer:
                self.note("未收到最终回答。请缩短问题或关闭深度思考后重试。", True)
                return
            self.history = (self.history + [user, {"role": "assistant", "content": answer}])[-12:]
            self.cards = (self.cards + [(text, thumb, answer, thinking)])[-6:]
            self.prompt.value = ""
            if self.photo:
                self.discard()
            self.note("回答达到长度上限，可追问“继续”。" if choice.get("finish_reason") == "length"
                      else f"已保留 {len(self.cards)} 轮对话 · 仅当前内核")
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            self.note("请求超时、连接中断或响应格式异常。草稿已保留，请检查 Cell 5b。", True)
        finally:
            self.busy = False
            for widget in (self.send, self.clear, self.remove, self.prompt, self.think):
                widget.disabled = False
            self.upload.disabled = not self.vision
            self.render()


if globals().get("kaggle_chat") is not None:
    kaggle_chat.panel.close()
kaggle_chat = NotebookChat()
display(kaggle_chat.panel)
