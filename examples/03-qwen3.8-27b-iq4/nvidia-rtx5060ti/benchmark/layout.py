"""Repository layout helpers shared by the example's build and benchmark drivers."""
from pathlib import Path


def repository_root(start):
    """Return the checkout root: the first ancestor holding pyproject.toml and the flagmega package."""
    here = Path(start).resolve()
    for candidate in (here, *here.parents):
        if (candidate / 'pyproject.toml').is_file() and any(
                (candidate / relative / '__init__.py').is_file()
                for relative in ('src/flagmega', 'python/triton/flagmega')):
            return candidate
    raise RuntimeError(f'repository root not found above {start}')


def package_dir(repo):
    """Return the flagmega package directory for a FlagMega or a FlagTree checkout."""
    for relative in ('src/flagmega', 'python/triton/flagmega'):
        candidate = Path(repo) / relative
        if candidate.is_dir():
            return candidate
    raise RuntimeError(f'flagmega package not found under {repo}')
