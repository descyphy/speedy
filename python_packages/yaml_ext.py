#
# This is a tool that allows you to read YAML files with env variables
# 1. Note: This tool only support the ${VAR} syntax (must with {})
# 2. To use this package, use this way to import package into Python
#  | import yaml_ext
# 3. Supporting functions:
#  1) yaml_ext.safe_load(f)
#   | Similar to the "yaml.safe_load(f)" method,
#   | but replace ${VAR} with exact value
#  2) yaml_ext.file_load(fileStr: str) -> dict
#   | Wrapped method of loading the dict from YAML file
#

import os, re
from ruamel.yaml import YAML


_yaml = YAML(typ='rt')
_yaml.preserve_quotes = False


def file_load(file_str: str) -> dict:
    with open(file_str, 'r') as f:
        return _yaml_env_cvt(_yaml.load(f))
    
def file_dump(data, file_str: str):
    with open(file_str, 'w') as f:
        _yaml.dump(data, f)
    return

# Tool to replace ${VAR} with exact value
def _yaml_env_cvt(input_dict: dict) -> dict:
    pattern = re.compile(r'\$\{([^}]+)\}')
    output_dict = {}
    for key, value in input_dict.items():
        if isinstance(value, str):
            matches = pattern.findall(value)
            for match in matches:
                env_value = os.getenv(match, '')
                value = value.replace(f'${{{match}}}', env_value)
            output_dict[key] = value
        elif isinstance(value, dict):
            output_dict[key] = _yaml_env_cvt(value)
        else:
            output_dict[key] = value
    return output_dict

def __getattr__(name):
    return getattr(_yaml, name)