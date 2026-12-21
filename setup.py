"""Initialize dependencies and a local configuration without replacing an existing key."""
from pathlib import Path
import subprocess
import sys


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("需要 Python 3.10 或更新版本。")
    root = Path(__file__).resolve().parent
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(root / "requirements.txt")])
    env = root / ".env"
    try:
        with env.open("x", encoding="utf-8") as settings:
            settings.write("DEEPSEEK_API_KEY=\n")
    except FileExistsError:
        print("保留已有 .env 配置。")
    else:
        print("已创建 .env，请填写 DEEPSEEK_API_KEY。")
    print("启动：python main.py")


if __name__ == "__main__":
    main()
