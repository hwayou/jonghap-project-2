"""설정이 가리키는 외부 Python 파일을 디렉터리별로 구분해 로드한다."""

import os
import sys
from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import RLock
from types import ModuleType

_load_lock = RLock()


def load_file_module(path: Path) -> ModuleType:
    root = path.parent
    while root != root.parent and (root / "__init__.py").is_file():
        root = root.parent
    # 독립된 경로의 동명 어댑터를 구분하고 지연된 상대 import에도 같은 경로를 제공한다.
    namespace = "_dilemma_zone_local_" + sha256(os.fsencode(root)).hexdigest()
    with _load_lock:
        if namespace not in sys.modules:
            spec = ModuleSpec(namespace, loader=None, is_package=True)
            spec.submodule_search_locations = [str(root)]
            sys.modules[namespace] = module_from_spec(spec)
        parent = ".".join((namespace, *path.parent.relative_to(root).parts))
        package = import_module(parent)
        if path.name == "__init__.py":
            return package
        name = f"{parent}.{path.stem}"
        if "." in path.stem or (path.parent / path.stem / "__init__.py").is_file():
            name = f"{parent}._file_{os.fsencode(path.name).hex()}"
        if name in sys.modules:
            return sys.modules[name]
        file_spec = spec_from_file_location(name, path)
        if file_spec is None or file_spec.loader is None:
            raise ImportError(f"cannot load Python adapter {path}")
        module = module_from_spec(file_spec)
        sys.modules[name] = module
        try:
            file_spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
        setattr(package, name.rsplit(".", 1)[-1], module)
        return module
