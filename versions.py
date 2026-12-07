# File kiểm tra phiên bản của các gói Python được cài đặt trong môi trường hiện tại.
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = {
    "Python": None,
    "PyTorch": "torch",
    "Torchvision": "torchvision",
    "Ultralytics": "ultralytics",
    "OpenCV": "opencv-python",
    "NumPy": "numpy",
    "Pandas": "pandas",
    "Matplotlib": "matplotlib",
    "Seaborn": "seaborn",
    "Scikit-learn": "scikit-learn",
    "Streamlit": "streamlit",
    "Pillow": "Pillow",
    "PyYAML": "PyYAML",
    "tqdm": "tqdm",
    "IPython Kernel": "ipykernel",
}

def get_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "NOT INSTALLED"

def main():
    label_width = max(len(label) for label in PACKAGES)

    for label, package_name in PACKAGES.items():
        installed_version = (
            sys.version.split()[0] if package_name is None else get_version(package_name)
        )
        print(f"{label:<{label_width}} : {installed_version}")

if __name__ == "__main__":
    main()