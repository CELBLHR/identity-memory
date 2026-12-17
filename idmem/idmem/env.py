# -*- coding: utf-8 -*-
"""读取 idmem/.env（如果存在），把键值塞进环境变量。

只在本机使用：`.env` 里放 key，不提交、不外传。
已存在的环境变量优先，不会被覆盖。
"""
import os


def env_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
    )


def load_env(path=None):
    target = path or env_path()
    if not os.path.exists(target):
        return False
    with open(target, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    return True
