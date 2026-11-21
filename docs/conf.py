import os
import sys
sys.path.insert(0, os.path.abspath('..'))

project = 'BioGA-X'
copyright = '2026, BioGA-X Team'
author = 'BioGA-X Team'
release = '1.0.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_logo = '_static/Logo_square.png'
html_css_files = [
    'custom.css',
]

html_theme_options = {
    'logo_only': True,
    'version_selector': False,
    'collapse_navigation': True,
    'includehidden': False,
    'navigation_depth': 2,
}
