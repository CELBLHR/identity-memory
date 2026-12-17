# -*- coding: utf-8 -*-
from .env import load_env

load_env()

from .server import serve  # noqa: E402  （必须先加载 .env，再建 app）

serve()
