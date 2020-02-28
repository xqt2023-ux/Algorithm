from .pyalgorithm import *

import importlib
globals().update(importlib.import_module('pyalgorithm.pyalgorithm').__dict__)
