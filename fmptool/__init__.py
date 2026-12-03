"""fmptool - Inter 2027/28 decision tool.

Subpackages (one per step of the decision pipeline; more to come):
    fmptool.common      shared: event loading (io, pqlite), pitch plots (plotting), tables and profile maps (display)
    fmptool.gamemodel   Model of Play: build-up, progression, finishing, attacking transition, report, weekly update
    fmptool.paths       where the data, assets, outputs and website live (relative to the repository)

Usage:
    from fmptool import paths
    from fmptool.gamemodel import core as gc, buildup as bu, report as gr
"""
__version__ = '0.1.0'
