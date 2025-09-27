"""
Setup script for the Graph-Informed SKCI package.
"""
from setuptools import setup, find_packages
import os

# Read the README file for the long description
def read_readme():
    with open(os.path.join(os.path.dirname(__file__), 'README.md'), 'r', encoding='utf-8') as f:
        return f.read()

# Read requirements
def read_requirements():
    with open(os.path.join(os.path.dirname(__file__), 'requirements.txt'), 'r') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name="graph-informed-skci",
    version="0.1.0",
    author="Graph-Informed SKCI Team",
    description="Graph-Informed Signature Kernels for Causal Discovery",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/graph-informed-skci",
    packages=find_packages(),
    package_dir={'': 'src'},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.910",
        ],
    },
    entry_points={
        "console_scripts": [
            "gi-skci-test=test_gi_skci:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)