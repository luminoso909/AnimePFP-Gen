#!/bin/zsh
# 在访达中双击即可。权重和图片都留在这台电脑。
cd -- "${0:A:h}" || exit 1
if [[ -x .venv/bin/python ]] && .venv/bin/python -c 'import importlib.util as i,sys; sys.exit(not all(i.find_spec(x) for x in ("minigen","transformers","diffusers","safetensors")))' ; then
  exec .venv/bin/python -m minigen studio --open --port 0
fi
if command -v uv >/dev/null 2>&1; then
  exec uv run --locked --extra latent --extra conditioning animepfp-gen studio --open --port 0
fi
echo '请先在项目目录运行 uv sync --locked --extra latent --extra conditioning，再双击本文件。'
read -sk '?按任意键关闭'
