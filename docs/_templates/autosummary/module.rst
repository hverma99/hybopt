{#- One page per module, with the full docstring of every public function and class (Sphinx's
    default template lists only their first lines). Packages also list their submodules. -#}
{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}
   :members:
   :ignore-module-all:
{% if modules %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% endif %}
