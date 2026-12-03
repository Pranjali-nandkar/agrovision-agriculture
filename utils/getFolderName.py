import os

folder_path = "data/images/Raw"

folders = [
    name for name in os.listdir(folder_path)
    if os.path.isdir(os.path.join(folder_path, name))
]

print(folders)