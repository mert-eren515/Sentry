"""The sentry's modules. main.py and enroll.py in the project folder run them.

Keep this file free of imports: main.py and enroll.py run `from sentry import
gpu` and call gpu.enable() before anything loads torch or onnxruntime, and an
import here would run first.
"""
