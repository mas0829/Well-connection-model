# -*- coding: utf-8 -*-
"""pymrst local web workbench package."""
from __future__ import absolute_import

import matplotlib
matplotlib.use("Agg")

from pymrst.web.app import create_app

__all__ = ["create_app"]
