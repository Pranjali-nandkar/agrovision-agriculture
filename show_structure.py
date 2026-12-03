import os

root_dir = "."

for root, dirs, files in os.walk(root_dir):
    dirs[:] = [
        d for d in dirs
        if d.lower() != "data"
        and d not in {".git", "venv", "__pycache__", "node_modules"}
    ]

    level = root.replace(root_dir, "").count(os.sep)
    print("    " * level + os.path.basename(os.path.abspath(root)) + "/")

    for file in files:
        print("    " * (level + 1) + file)