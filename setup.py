from setuptools import setup, find_packages

setup(
    name="driftimpact",
    version="1.0.0",
    description="A comprehensive library for data and concept drift detection with performance impact analysis",
    author="Model Performance Team",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scipy",
        "matplotlib",
        "seaborn",
        "tabulate",
        "scikit-learn"
    ],
    python_requires=">=3.7",
)
