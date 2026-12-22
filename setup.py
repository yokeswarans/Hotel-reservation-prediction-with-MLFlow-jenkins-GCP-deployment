from setuptools import setup,find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="Hotel-reservation-prediction-with-MLFlow-jenkins-GCP-deployment",
    version="0.1",
    author="Yokeswarans",
    packages=find_packages(),
    install_requires = requirements,
)