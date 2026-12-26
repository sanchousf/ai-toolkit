from pathlib import Path

__all__ = ['CADPaths']

class CADPaths:
    DIR_NAME: str
    CACHE_SUBDIR: str
    TMP_SUBDIR: str
    SCENES_SUBDIR: str
    ASSETS_SUBDIR: str
    APP_VENDOR_DIR: str
    APP_NAME_DIR: str
    PACKAGE_EXT: str
    PYTHON_EXT: str
    CACHE_FILE_EXT: str
    CACHE_GLOB: str
    TEMP_SUFFIX: str
    SETTINGS_FILE: str
    MANIFEST_FILE: str
    PARAMS_FILE: str
    PROJECT_FILE: str
    IGNORE_FILE: str
    TRUST_REGISTRY_FILE: str
    TRUSTED_KEYS_FILE: str
    DEFAULT_PRIVATE_KEY_FILE: str
    DEFAULT_PUBLIC_KEY_FILE: str
    APPROVALS_FILE: str
    SANDBOX_CONFIG_FILE: str
    DEFAULT_ENTRY_SCENE_FILE: str
    SANDBOX_CACHE_PREFIX: str
    SANDBOX_TMP_PREFIX: str
    SANDBOX_CWD_PREFIX: str
    SANDBOX_RUN_PREFIX: str
    SANDBOX_RUN_CWD_SUBDIR: str
    SANDBOX_RUN_ENV_TMP_SUBDIR: str
    PACKAGE_EXTRACT_PREFIX: str
    PACKAGE_CACHE_PREFIX: str
    @classmethod
    def home_dir(cls) -> Path: ...
    @classmethod
    def home_cache_dir(cls) -> Path: ...
    @classmethod
    def home_tmp_dir(cls) -> Path: ...
    @classmethod
    def app_data_dir(cls) -> Path: ...
    @classmethod
    def trust_registry_path(cls) -> Path: ...
    @classmethod
    def trusted_keys_path(cls) -> Path: ...
    @classmethod
    def default_private_key_path(cls) -> Path: ...
    @classmethod
    def default_public_key_path(cls) -> Path: ...
    @classmethod
    def approvals_registry_path(cls) -> Path: ...
    @classmethod
    def sandbox_config_path(cls) -> Path: ...
    @classmethod
    def data_dir(cls, root: str | Path | None = None) -> Path: ...
    @classmethod
    def cache_dir(cls, root: str | Path | None = None) -> Path: ...
    @classmethod
    def tmp_dir(cls, root: str | Path | None = None) -> Path: ...
    @classmethod
    def scenes_dir(cls, root: str | Path) -> Path: ...
    @classmethod
    def assets_dir(cls, root: str | Path) -> Path: ...
    @classmethod
    def settings_relpath(cls) -> Path: ...
    @classmethod
    def cache_relpath(cls) -> Path: ...
    @classmethod
    def tmp_relpath(cls) -> Path: ...
    @classmethod
    def manifest_path(cls, root: str | Path) -> Path: ...
    @classmethod
    def params_path(cls, root: str | Path) -> Path: ...
    @classmethod
    def project_file_path(cls, root: str | Path) -> Path: ...
    @classmethod
    def ignore_file_path(cls, root: str | Path) -> Path: ...
    @classmethod
    def default_entry_scene_relpath(cls) -> str: ...
    @classmethod
    def cache_file_name(cls, key_hash: str) -> str: ...
    @classmethod
    def cache_archive_path(cls, filename: str) -> str: ...
    @classmethod
    def temp_file_for(cls, path: str | Path) -> Path: ...
    @classmethod
    def sandbox_run_dir_name(cls, pid: int, nonce: str) -> str: ...
