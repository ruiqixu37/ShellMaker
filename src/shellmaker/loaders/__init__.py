"""
Input-format loaders.

Each loader parses an external scene format into a ShellMaker scaffold
dict (walls, floors, ceilings, plus format-specific extras such as
existing doors/windows and floor polygons):

- :mod:`.holodeck` — Holodeck / AI2-THOR style JSON scenes

The modules are also runnable as standalone converters, e.g.::

    python -m shellmaker.loaders.holodeck --input scene.json --output scaffold.json
"""
