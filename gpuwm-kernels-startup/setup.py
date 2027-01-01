"""Keep checkout and extraction times out of the kernel wheel."""
import os

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel as _Wheel


class KernelWheel(_Wheel):
    def run(self):
        if "SOURCE_DATE_EPOCH" in os.environ:
            return super().run()
        os.environ["SOURCE_DATE_EPOCH"] = "315532800"  # first date representable in a ZIP
        try:
            return super().run()
        finally:
            del os.environ["SOURCE_DATE_EPOCH"]


setup(cmdclass={"bdist_wheel": KernelWheel})
