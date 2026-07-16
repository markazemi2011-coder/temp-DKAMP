from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="elastic_kocc_anomaly_detection",
    version="1.0.0",
    author="Yousof Ghalenoei",
    author_email="",
    description="One-Class Anomaly Detection using Elastic Net and Convex Hull with Dual QP/DKAMP Solvers",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/YousfLHC/elastic-kocc-anomaly-detection",
    packages=find_packages(where="elastic_kocc_anomaly_detection"),
    package_dir={"": "."},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "networkx>=2.6.0",
        "tqdm>=4.62.0",
        "matplotlib>=3.5.0",
        "qpsolvers>=1.0.0",
        "scipy>=1.7.0",
    ],
    extras_require={
        "dev": ["pytest>=6.0", "black", "flake8"],
    },
)
