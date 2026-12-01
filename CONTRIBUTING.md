# batchcorder Repository

This repository contains batchcorder, a Rust-backed Python library for caching Arrow record-batch streams so they can be replayed multiple times from a source that can only be read once.

## 📦 Architecture

The project consists of:

- **Python API** (`python/`): Python interface and bindings
- **Rust bindings** (`crates/batchcorder-py/src/`): the `batchcorder` PyO3 extension
- **Rust Core** (`crates/batchcorder-core/`): the cache itself, in pure Rust (no PyO3)
- **DataFusion provider** (`crates/batchcorder-datafusion*/`): the separate `batchcorder-datafusion` wheel
- **Tests** (`tests/`): Test suite for verifying functionality
- **Documentation** (`docs/`): Project documentation

The Rust core implements the `StreamCache` functionality using:
- Arrow C Stream interface for compatibility
- Arrow IPC stream format for on-disk serialisation
- PyO3 for Python interoperability

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- Rust toolchain (stable)
- `uv` for dependency management

### Setup Commands

```bash
# Install dependencies without building the extension.
uv sync --no-install-project --dev

# When working on batchcorder-datafusion, sync the datafusion group as well:
# it installs the datafusion host its tests run against.
uv sync --no-install-project --dev --group datafusion

# For docs development, include docs group
uv sync --no-install-project --dev --group docs

# `uv sync` removes packages from groups it is not given, so list every group
# you need in a single call, e.g.:
uv sync --no-install-project --dev --group datafusion --group docs

# Build the extension
uv run maturin develop --uv

# Build the separate batchcorder-datafusion wheel (slower: compiles
# DataFusion).  Needed by its tests and by the pyright-datafusion and
# mypy-stubtest-datafusion pre-commit hooks, which fail without it.
uv run maturin develop --uv -m crates/batchcorder-datafusion-py/Cargo.toml
```

### Environment variables

The tracked `.envrc` sets them with [direnv](https://direnv.net/): run
`direnv allow` once per checkout. It sets `UV_NO_SYNC=1`, so `uv run`
never re-syncs the virtual environment, and, once `.venv` exists, the
PyO3 variables that let bare `cargo` share `maturin develop`'s build
cache. Without direnv, export `UV_NO_SYNC=1` in your shell profile.

Secrets go in `.envrc.secrets`, personal settings in `.envrc.user`;
both are gitignored and loaded when present.

## 🧪 Testing

### Run Tests

```bash
# Run the batchcorder tests (tests/ and the README examples)
uv run pytest

# Run specific test files or modules
uv run pytest tests/test_module.py

# Run the batchcorder-datafusion tests.  Needs the datafusion group
# (`uv sync --no-install-project --dev --group datafusion`) and the
# batchcorder-datafusion wheel; see Setup Commands.  Without the group,
# collection fails with `ModuleNotFoundError: No module named 'datafusion'`.
uv run pytest crates/batchcorder-datafusion-py/tests
```

CI runs each package's tests and lint only when a pull request touches that
package, or code both share (`crates/batchcorder-core`,
`crates/batchcorder-pyo3`, the lock files, the workspace configuration); see
the `changes` job in `.github/workflows/ci.yaml`.  The `ci-ok` job sums up the
result.

### Testing Guidelines

- All changes must be tested
- Look to see if your tests could go in an existing file before adding a new file
- Get your tests to pass before committing
- Run `uv run pre-commit run --all-files` before pushing code (build both
  extensions first; see Setup Commands)

## 📝 Code Style

### Rust Guidelines

- Avoid patterns that require `panic!`, `unreachable!`, or `.unwrap()`
- Prefer let chains (`if let` combined with `&&`) over nested `if let` statements
- Use `#[expect()]` over `[allow()]` for suppressing Clippy lints
- Use comments purposefully to explain invariants and unusual decisions

### Python Guidelines

- Follow existing code style in neighboring files
- Use type hints where appropriate
- Keep functions small and focused

### Code Examples

```rust
// ✅ Good: Proper error handling with let chains
if let Some(value) = optional_value && value.is_valid() {
    // Handle valid value
    process_value(value);
}

// ❌ Bad: Nested if let statements
if let Some(value) = optional_value {
    if value.is_valid() {
        // Handle valid value
        process_value(value);
    }
}
```

```python
# ✅ Good: Type hints and clear function naming
def calculate_total(items: List[Item]) -> float:
    """Calculate the total price of items."""
    return sum(item.price for item in items)

# ❌ Bad: No type hints, vague function name
def process(x):
    # Process something
    pass
```

## 📂 Project Structure

```
batchcorder/
├── python/          # Python API and bindings
├── Cargo.toml       # Virtual Cargo workspace (shared configuration only)
├── crates/
│   ├── batchcorder-py/             # `batchcorder` PyO3 extension
│   ├── batchcorder-core/           # Rust cache (no PyO3)
│   ├── batchcorder-pyo3/           # PyO3 glue shared by both extensions
│   ├── batchcorder-datafusion/     # DataFusion TableProvider (no PyO3)
│   └── batchcorder-datafusion-py/  # `batchcorder-datafusion` wheel
├── tests/           # Test suite
├── docs/            # Documentation
├── CONTRIBUTING.md  # Contribution guidelines (this file)
└── README.md         # Human-readable overview
```

## 🔧 Development Workflow

1. **Create a feature branch**: `git checkout -b feature/your-feature`
2. **Make changes**: Follow code style guidelines
3. **Run tests**: `uv run pytest`
4. **Run pre-commit**: `uv run pre-commit run --all-files`
5. **Commit changes**: Use clear, descriptive commit messages
6. **Push and create PR**: Get code review before merging

## 🚢 Releasing

### Prerequisites

Install `cargo-edit` for version bumping:

```bash
cargo install cargo-edit
```

### Release Process

Four things are released independently, each by its own tag:

| package | what it publishes | tag |
|---|---|---|
| `batchcorder` | the `batchcorder` wheel (PyPI) | `batchcorder-vX.Y.Z` |
| `batchcorder-datafusion` | the `batchcorder-datafusion` wheel (PyPI) | `batchcorder-datafusion-vX.Y.Z` |
| `batchcorder-datafusion` | the `batchcorder-datafusion` crate (crates.io) | `batchcorder-datafusion-crate-vX.Y.Z` |
| `crates` | the `batchcorder-core` and `batchcorder-pyo3` crates (crates.io) | `crates-vX.Y.Z` |

Use the release script, passing the package and the bump type (or an explicit
version):

```bash
bash scripts/build-release.sh batchcorder <major|minor|patch>
bash scripts/build-release.sh batchcorder-datafusion <major|minor|patch|X.Y.Z>
bash scripts/build-release.sh crates <major|minor|patch|X.Y.Z>
```

This will:
1. Switch to upstream `main` and pull the latest changes
2. Bump the version of the package's crates using `cargo set-version`:
   `crates/batchcorder-py`; `crates/batchcorder-datafusion-py` and
   `crates/batchcorder-datafusion` together; or `crates/batchcorder-core` and
   `crates/batchcorder-pyo3` together
3. Create a `release-<package>-<version>` branch
4. Commit the version change
5. Push the branch to upstream

After the release PR merges, publish a GitHub release with the tag from the
table (for example `batchcorder-v0.2.0`, `batchcorder-datafusion-v55.0.1` or
`crates-v0.2.0`). The tag selects what `ci-release.yaml` builds and uploads,
and must match the version of every crate it covers. A `batchcorder-datafusion`
release can publish the crate, the wheel or both: the crate can ship before
the wheel, while datafusion-python is not yet on its DataFusion major.

Uploads use trusted publishing; the workflows hold no API token. Each PyPI
project (`batchcorder`, `batchcorder-datafusion`) has a trusted publisher for
this repository, `ci-release.yaml` and the `pypi` GitHub environment; the
TestPyPI projects have one for `ci-pre-release.yaml` and the `testpypi`
environment. Each crate on crates.io has one for `ci-release.yaml` and the
`crates-io` environment. crates.io can only add a trusted publisher to a crate
that exists, so the first version of a crate is published by hand with
`cargo publish` and an API token. The `pypi` and `crates-io` environments only
deploy from release tags, and a manual `ci-release.yaml` dispatch must run on
a release tag whose package matches the one chosen (for a
`batchcorder-datafusion-crate-v*` tag, choose `batchcorder-datafusion-crate`);
the `which` job checks
both before anything builds. The `testpypi` environment deploys from `main`
and `release-*` branches, so `ci-pre-release.yaml` can test a release branch
before its PR merges.

Versioning rules:
- The major version of `batchcorder-datafusion`, wheel and crate alike, is the
  DataFusion major it is built on. Moving to a new DataFusion major sets it
  explicitly (`bash scripts/build-release.sh batchcorder-datafusion 56.0.0`),
  together with the README compatibility table.  Also compare the fields of
  `FFI_LogicalExtensionCodec` up to `version` between the two datafusion-ffi
  majors: `check_ffi_version` reads `version` at this extension's offset.
- `batchcorder-core` and `batchcorder-pyo3` share one version. Their public
  API uses Arrow types, so a change of the workspace Arrow major is a breaking
  change for them: release it as a breaking version (a minor bump while they
  are `0.x`).
- A user-visible change in `crates/batchcorder-core` or
  `crates/batchcorder-pyo3` is compiled into both wheels, so release both
  packages. Such a change shows up in both release drafts. If it changes the
  public API of those crates, also release `crates` and then the
  `batchcorder-datafusion` crate, which depends on `batchcorder-core`.

## 🛑 Boundaries

### Never Touch

- `.env*` files - Environment variables
- `target/` - Rust build artifacts
- `__pycache__/` - Python cache files
- `node_modules/` - Node.js dependencies (if any)
- `*.lock` files - Dependency lock files

### Always Do

- Write tests for new functionality
- Run existing tests before committing
- Follow code style guidelines
- Document public APIs

### Ask First

- Major architectural changes
- Breaking changes to public APIs
- Changes to CI/CD configuration
- Dependency updates

## 📖 Documentation

### Dependencies

Documentation requires:
- Quarto for rendering .qmd files to Markdown
- Sphinx for building HTML documentation
- Python dependencies listed in `docs/requirements.txt`

Install documentation dependencies:
```bash
uv sync --no-install-project --dev --group docs
```

### Building Documentation

```bash
# Render Quarto files to Markdown
make quarto

# Build Sphinx HTML documentation
make sphinx

# Build both (quarto + sphinx)
make docs

# Clean documentation build artifacts
make clean-docs
```

### Quarto Usage

- Quarto source files are in `docs/quarto/`
- Configuration in `docs/quarto/_quarto.yml`
- Code execution is disabled in Quarto (requires compiled Rust extension)
- Output directory: `docs/source/`

### Documentation Structure

```
docs/
├── quarto/           # Quarto source files (.qmd)
│   ├── how-to/       # How-to guides
│   ├── reference/    # Reference documentation
│   ├── tutorials/    # Tutorials
│   └── _quarto.yml   # Quarto configuration
├── source/           # Generated Markdown files
├── build/            # Built HTML documentation
├── requirements.txt  # Documentation dependencies
└── Makefile           # Documentation build targets
```

### Documentation Guidelines

- Write for a developer audience
- Focus on clarity and practical examples
- Keep documentation up-to-date with code changes
- Use Markdown format for documentation files
- Follow the structure defined in Quarto configuration

## 🤖 Agent-Specific Instructions

### For Coding Agents

- You are a Rust/Python developer working on the batchcorder project
- Focus on the Rust crates (`crates/`) and Python bindings (`python/`)
- Follow the existing architecture and patterns
- Never modify files outside the project scope

### For Documentation Agents

- You are a technical writer for the batchcorder project
- Read code from `crates/` and `python/` to understand functionality
- Write documentation in `docs/quarto/` using Quarto format
- Follow the documentation guidelines above

### For Testing Agents

- You are a QA engineer for the batchcorder project
- Write tests in the `tests/` directory
- Ensure tests cover edge cases and error conditions
- Never remove failing tests without authorization

## 🔄 Version Control

### Git Workflow

- Use feature branches for new functionality
- Use fix branches for bug fixes
- Create draft PRs for work-in-progress
- Require at least one approval before merging
- Squash merge for clean history

### Commit Message Format

```
<type>(<scope>): <subject>
<BLANK LINE>
<body>
<BLANK LINE>
<footer>
```

Where:
- `type`: feat, fix, docs, style, refactor, perf, test, chore
- `scope`: module or component affected
- `subject`: brief description of changes
- `body`: detailed explanation (optional)
- `footer`: breaking changes or issue references (optional)

## 🔒 Security

### Security Guidelines

- Never commit secrets or API keys
- Keep dependencies up-to-date
- Follow Rust's security best practices
- Use secure coding practices in Python

## 📚 Resources

- [Arrow Documentation](https://arrow.apache.org/docs/)
- [PyO3 Documentation](https://pyo3.rs/)
- [Rust Documentation](https://doc.rust-lang.org/)
- [Python Documentation](https://docs.python.org/3/)
- [Quarto Documentation](https://quarto.org/docs/)
- [Sphinx Documentation](https://www.sphinx-doc.org/)

## 🤝 Contributing

We welcome contributions! Please:

1. Read the CONTRIBUTING.md file thoroughly
2. Follow the development guidelines
3. Write tests for your changes
4. Submit a pull request with clear description
5. Be responsive to feedback and reviews

## 📜 License

This project is licensed under the Apache License. See the LICENSE file for details.
