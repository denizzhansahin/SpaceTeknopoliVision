from setuptools import find_packages, setup

setup(
    name="spaceteknopolivision",
    version="3.1.0",
    description="SpaceTeknopoliVision (STV) — Edge-Native C++20 & PyTorch Computer Vision Framework",
    author="Denizhan Sahin",
    author_email="denizhan@linksphere.tr",
    url="https://vision.linksphere.tr",
    packages=find_packages(
        include=["stv_net*"],
        exclude=["tests*", "tools*", "build*", "runs*", "mcp*", "examples*"],
    ),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
        "scipy>=1.10.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
        "cryptography>=41.0.0",
    ],
    entry_points={
        "console_scripts": [
            "stv-net=stv_net.cli:main",
        ],
    },
)
