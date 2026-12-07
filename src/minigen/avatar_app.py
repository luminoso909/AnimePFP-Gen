"""在本机提供头像生成页面，将推理结果写入用户指定的目录。"""

import argparse
import json
import math
import pickle
import sys
import time
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from minigen._typing import JsonDict
from minigen.avatar_assets import discover_defaults


@dataclass(frozen=True)
class GenerationForm:
    """一份已校验的本地采样请求，路径相对于服务的工作目录展开。"""

    prompt: str
    checkpoint: Path
    clip_dir: Path
    vae_dir: Path
    output_dir: Path
    sampler: str
    steps: int
    cfg: float
    seed: int
    noise_scale: float
    count: int
    device: str
    weights: str

    @classmethod
    def parse(
        cls,
        data: JsonDict,
    ) -> "GenerationForm":
        """把网页参数转换为推理与保存需要的值。

        Args:
            data: 网页提交的 JSON 对象。

        Raises:
            ValueError: 必填文本、路径、枚举、数值类型或取值范围不符合表单约定。

        Results:
            GenerationForm: 使用本地绝对路径的请求。
        """
        if not isinstance(data.get("prompt"), str):
            raise ValueError("提示词需为文本，可留空生成无条件头像。")
        for key in ("checkpoint", "clip_dir", "vae_dir", "output_dir"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f"请填写 {key}。")
        for key in ("checkpoint", "clip_dir", "vae_dir", "output_dir"):
            if "://" in data[key]:
                raise ValueError(f"{key} 需要本机文件路径，请勿填写网址。")
        for key, choices in (
            ("sampler", ("euler", "heun")),
            ("weights", ("ema", "online")),
            ("device", ("auto", "cpu", "mps", "cuda")),
        ):
            if data.get(key) not in choices:
                raise ValueError(f"{key} 可选值为 {' / '.join(choices)}。")
        for key, lo, hi in (("count", 1, 16), ("steps", 1, 200), ("seed", 0, 2**32 - 1)):
            if type(data.get(key)) is not int or not lo <= data[key] <= hi:
                raise ValueError(f"{key} 请填 {lo} 至 {hi} 的整数。")
        if data["seed"] + data["count"] - 1 > 2**32 - 1:
            raise ValueError("这一组图片的种子超出范围，请降低起始种子或张数。")
        for key, hi in (("cfg", 30), ("noise_scale", 4)):
            v = data.get(key)
            if type(v) not in (int, float) or not (0 <= v <= hi and math.isfinite(v)):
                raise ValueError(f"{key} 请填 0 至 {hi} 之间的有限数值。")
        paths = {
            key: Path(data[key].strip()).expanduser().resolve()
            for key in ("checkpoint", "clip_dir", "vae_dir", "output_dir")
        }
        return cls(
            **paths,
            prompt=data["prompt"].strip(),
            sampler=data["sampler"],
            weights=data["weights"],
            device=data["device"],
            steps=data["steps"],
            cfg=data["cfg"],
            seed=data["seed"],
            noise_scale=data["noise_scale"],
            count=data["count"],
        )


class AvatarServer(ThreadingHTTPServer):
    """仅监听本机，重复使用已加载的模型，并只对外提供本进程生成的预览。"""

    daemon_threads = True

    def __init__(
        self,
        port: int,
    ) -> None:
        """初始化本机 HTTP 监听和单次推理锁。

        Args:
            port: 监听端口，0 由系统分配可用端口。

        Raises:
            OSError: 端口绑定或监听失败。

        副作用:
            打开本地监听套接字。
        """
        super().__init__(("127.0.0.1", port), AvatarHandler)
        self.defaults = discover_defaults()
        self.generation_lock = Lock()
        self.previews: dict[str, Path] = {}
        self.engine = None

    def generate(
        self,
        form: GenerationForm,
    ) -> JsonDict:
        """按表单生成图片和复现记录，给每张图片分配本地预览 URL。

        Args:
            form: 已解析的表单，调用时由请求处理器持有推理锁。

        Raises:
            OSError: 无法读取组件或写入输出目录。
            ValueError: 权重、标签或配置与采样不兼容。
            RuntimeError: 推理设备或张量计算不可用。

        Results:
            JsonDict: 图片的绝对路径、种子、预览 URL，另含设备、耗时和记录文件地址。

        副作用:
            缓存最近使用的本地模型，创建独立结果目录并写入 PNG 和 JSON。
        """
        from minigen.avatar_inference import AvatarGenerator

        start = time.perf_counter()
        form.output_dir.mkdir(parents=True, exist_ok=True)
        if self.engine is None:
            self.engine = AvatarGenerator()
        args = asdict(form)
        del args["output_dir"]
        pictures, meta = self.engine.generate(**args)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = form.output_dir / f"AnimePFP-Gen-{stamp}-{uuid4().hex[:12]}"
        folder.mkdir()
        images = []
        for i, (picture, seed) in enumerate(zip(pictures, meta["seeds"], strict=True), 1):
            target = folder / f"{i:02d}-seed-{seed}.png"
            picture.save(target, format="PNG")
            url = "/images/" + uuid4().hex + ".png"
            self.previews[url] = target
            images.append({"path": str(target), "url": url, "seed": seed})
        elapsed = round(time.perf_counter() - start, 3)
        receipt = folder / "generation.json"
        record = {
            "parameters": asdict(form),
            "inference": meta,
            "seconds": elapsed,
            "images": [{k: v for k, v in item.items() if k != "url"} for item in images],
        }
        receipt.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
        )
        return {
            "images": images,
            "device": meta["device"],
            "seconds": elapsed,
            "receipt": str(receipt),
        }


class AvatarHandler(BaseHTTPRequestHandler):
    """提供静态表单、采样操作和生成图预览，禁止网页指定任意文件读取地址。"""

    server: AvatarServer

    def reply(
        self,
        status: int,
        mime: str,
        body: bytes,
    ) -> None:
        """写出一个本地浏览器响应。

        Args:
            status: HTTP 状态码。
            mime: 返回内容的 MIME 类型。
            body: 完整响应字节。

        副作用:
            向客户端写出响应，若浏览器已关闭则结束传输。
        """
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def json_reply(
        self,
        status: int,
        payload: JsonDict,
    ) -> None:
        """用 UTF-8 返回 JSON。

        Args:
            status: HTTP 状态码。
            payload: 响应的数据或错误说明。

        副作用:
            写入一次浏览器响应。
        """
        self.reply(
            status,
            "application/json; charset=utf-8",
            json.dumps(payload, ensure_ascii=False).encode(),
        )

    def local_request(self) -> bool:
        """限制请求主机，并核对浏览器发来的来源，避免其他网页代发采样请求。

        Results:
            bool: 主机和存在的 Origin 是否与本机监听地址匹配。
        """
        host = self.headers.get("Host")
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update(("localhost", "127.0.0.1"))
        return host in allowed and self.headers.get("Origin") in (None, f"http://{host}")

    def do_GET(self) -> None:
        """提供页面、已发现的模型配置或本次进程生成的指定图片。

        副作用:
            读取页面或生成文件，并写出 HTTP 响应。
        """
        if not self.local_request():
            self.json_reply(403, {"error": "仅接受本地生成页面的请求。"})
            return
        route = urlsplit(self.path).path
        if route == "/":
            self.reply(
                200,
                "text/html; charset=utf-8",
                files("minigen").joinpath("avatar_ui.html").read_bytes(),
            )
        elif route == "/api/defaults":
            self.json_reply(200, self.server.defaults)
        elif route in self.server.previews:
            try:
                self.reply(200, "image/png", self.server.previews[route].read_bytes())
            except OSError:
                self.json_reply(404, {"error": "预览不可用，图片文件可能已移动。"})
        elif route == "/favicon.ico":
            self.reply(204, "image/x-icon", b"")
        else:
            self.json_reply(404, {"error": "没有这个页面或预览。请从主页重新生成。"})

    def do_POST(self) -> None:
        """接收同源的采样表单，串行执行推理并返回结果。

        副作用:
            持有推理锁时读写本地模型和结果，结束后释放锁并响应浏览器。
        """
        if not self.local_request():
            self.json_reply(403, {"error": "仅接受本地生成页面的请求。"})
            return
        if self.path != "/api/generate":
            self.json_reply(404, {"error": "未知操作。"})
            return
        if self.headers.get_content_type() != "application/json":
            self.json_reply(415, {"error": "需要 JSON 表单。"})
            return
        if not self.server.generation_lock.acquire(blocking=False):
            self.json_reply(409, {"error": "正在生成上一组图片，请稍后再试。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64 * 1024:
                self.json_reply(400, {"error": "表单为空或超过 64 KiB。"})
                return
            raw = json.loads(self.rfile.read(size))
            if not isinstance(raw, dict):
                self.json_reply(400, {"error": "表单必须为 JSON 对象。"})
                return
            self.json_reply(200, self.server.generate(GenerationForm.parse(raw)))
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            ArithmeticError,
            ImportError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            self.json_reply(400, {"error": str(exc) or type(exc).__name__})
        finally:
            self.server.generation_lock.release()


def main(
    argv: list[str] | None = None,
) -> int:
    """启动仅监听回环地址的头像工作台。

    Args:
        argv: 可选的端口和打开浏览器设置。

    Raises:
        SystemExit: 命令行参数非法时退出。

    Results:
        int: 正常关闭为 0，监听失败为 2。

    副作用:
        运行本机 HTTP 服务，可选择打开系统默认浏览器。
    """
    parser = argparse.ArgumentParser(prog="animepfp-gen studio", description=__doc__)
    parser.add_argument("--port", type=int, default=7860, help="本地端口，0 自动选择空闲端口")
    parser.add_argument("--open", action="store_true", help="启动后打开默认浏览器")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port 应在 0 到 65535 之间")
    try:
        server = AvatarServer(args.port)
    except OSError as exc:
        print(f"本机端口无法监听（{exc}），可用 --port 0 自动选择空闲端口。", file=sys.stderr)
        return 2
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"AnimePFP-Gen 头像工作台  {url}\n保持终端开启，按 Ctrl+C 停止。", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
