from __future__ import annotations

import inspect

import pytest
from mlflow.exceptions import MlflowException
from mlflow.store.jobs.abstract_store import AbstractJobStore
from mlflow.store.model_registry.abstract_store import AbstractStore as ModelRegistryAbstractStore
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.store.tracking.gateway.abstract_mixin import GatewayStoreMixin
from mlflow.store.tracking.mcp_server_registry.abstract_mixin import MCPServerRegistryMixin
from mlflow.store.tracking.skill_registry.abstract_mixin import SkillRegistryMixin

from riffdb_mlflow.job_store import RiffDBJobStore
from riffdb_mlflow.registry_store import RiffDBModelRegistryStore
from riffdb_mlflow.store import RiffDBTrackingStore

EXPECTED_ABSTRACT_METHODS = {
    "_search_runs",
    "create_experiment",
    "create_run",
    "delete_experiment",
    "delete_run",
    "get_experiment",
    "get_metric_history",
    "get_run",
    "link_traces_to_run",
    "log_batch",
    "log_inputs",
    "rename_experiment",
    "restore_experiment",
    "restore_run",
    "search_experiments",
    "update_run_info",
}

EXPECTED_REGISTRY_ABSTRACT_METHODS = {
    "create_model_version",
    "create_registered_model",
    "delete_model_version",
    "delete_model_version_tag",
    "delete_registered_model",
    "delete_registered_model_alias",
    "delete_registered_model_tag",
    "get_latest_versions",
    "get_model_version",
    "get_model_version_by_alias",
    "get_model_version_download_uri",
    "get_registered_model",
    "rename_registered_model",
    "search_model_versions",
    "search_registered_models",
    "set_model_version_tag",
    "set_registered_model_alias",
    "set_registered_model_tag",
    "transition_model_version_stage",
    "update_model_version",
    "update_registered_model",
}


def test_pinned_mlflow_abstract_surface_is_reviewed() -> None:
    declared = {
        name
        for name, member in inspect.getmembers(AbstractStore, predicate=inspect.isfunction)
        if getattr(member, "__isabstractmethod__", False)
    }
    assert declared == EXPECTED_ABSTRACT_METHODS


def test_pinned_mlflow_model_registry_surface_is_implemented() -> None:
    declared = {
        name
        for name, member in inspect.getmembers(
            ModelRegistryAbstractStore, predicate=inspect.isfunction
        )
        if getattr(member, "__isabstractmethod__", False)
    }
    assert declared == EXPECTED_REGISTRY_ABSTRACT_METHODS
    store = RiffDBModelRegistryStore("riffdb://mlflow-development")
    assert store.database == "mlflow-development"
    for webhook_method in (
        "create_webhook",
        "get_webhook",
        "list_webhooks",
        "list_webhooks_by_event",
        "update_webhook",
        "delete_webhook",
    ):
        method = getattr(RiffDBModelRegistryStore, webhook_method, None)
        assert callable(method), f"Missing {webhook_method} on RiffDBModelRegistryStore"
        base_method = getattr(ModelRegistryAbstractStore, webhook_method, None)
        assert method is not base_method


def test_store_constructs_from_official_entrypoint_shape_and_requires_secure_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "RIFFDB_MLFLOW_ENDPOINT",
        "RIFFDB_MLFLOW_TRUST_ROOT",
        "RIFFDB_MLFLOW_SERVER_NAME",
        "RIFFDB_MLFLOW_CREDENTIAL_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    store = RiffDBTrackingStore("riffdb://mlflow-development", "s3://artifacts")
    assert store.database == "mlflow-development"
    assert store.artifact_uri == "s3://artifacts"
    with pytest.raises(MlflowException, match="Missing required RiffDB MLflow"):
        store.get_experiment("1")


def test_extended_mlflow_3_15_tracking_surface_is_implemented() -> None:
    expected_extended_methods = {
        "start_trace",
        "get_trace",
        "get_trace_info",
        "batch_get_traces",
        "batch_get_trace_infos",
        "log_spans",
        "log_spans_async",
        "ingest_spans_out_of_order",
        "search_traces",
        "delete_traces",
        "_delete_traces",
        "calculate_trace_filter_correlation",
        "set_trace_tag",
        "delete_trace_tag",
        "link_traces_to_run",
        "unlink_traces_from_run",
        "link_prompts_to_trace",
        "get_assessment",
        "create_assessment",
        "update_assessment",
        "delete_assessment",
        "query_trace_metrics",
        "get_span_model_rollups",
        "get_columnar_span_model_rollups",
        "create_logged_model",
        "get_logged_model",
        "delete_logged_model",
        "finalize_logged_model",
        "set_logged_model_tags",
        "delete_logged_model_tag",
        "log_logged_model_params",
        "search_logged_models",
        "record_logged_model",
        "log_inputs",
        "log_outputs",
        "_search_datasets",
        "delete_tag",
        "get_metric_history_bulk",
        "get_metric_history_bulk_interval",
        "get_metric_history_bulk_interval_from_steps",
        "create_dataset",
        "get_dataset",
        "delete_dataset",
        "search_datasets",
        "set_dataset_tags",
        "delete_dataset_tag",
        "upsert_dataset_records",
        "_load_dataset_records",
        "delete_dataset_records",
        "get_dataset_experiment_ids",
        "add_dataset_to_experiments",
        "remove_dataset_from_experiments",
        "create_label_schema",
        "get_label_schema",
        "get_label_schema_by_name",
        "list_label_schemas",
        "update_label_schema",
        "delete_label_schema",
        "create_review_queue",
        "get_review_queue",
        "get_review_queue_by_name",
        "get_or_create_user_queue",
        "list_review_queues",
        "update_review_queue",
        "delete_review_queue",
        "add_items_to_review_queue",
        "list_review_queue_items",
        "set_review_queue_item_status",
        "remove_items_from_review_queue",
        "create_issue",
        "get_issue",
        "search_issues",
        "update_issue",
        "resolve_issues_for_merged_pull_request",
        "create_mcp_server",
        "get_mcp_server",
        "search_mcp_servers",
        "update_mcp_server",
        "delete_mcp_server",
        "create_mcp_server_version",
        "get_mcp_server_version",
        "get_mcp_server_version_by_alias",
        "get_latest_mcp_server_version",
        "search_mcp_server_versions",
        "update_mcp_server_version",
        "delete_mcp_server_version",
        "create_mcp_access_endpoint",
        "get_mcp_access_endpoint",
        "search_mcp_access_endpoints",
        "update_mcp_access_endpoint",
        "delete_mcp_access_endpoint",
        "set_mcp_server_tag",
        "delete_mcp_server_tag",
        "set_mcp_server_version_tag",
        "delete_mcp_server_version_tag",
        "set_mcp_server_alias",
        "delete_mcp_server_alias",
    }
    for method_name in expected_extended_methods:
        method = getattr(RiffDBTrackingStore, method_name, None)
        assert callable(method), f"Missing {method_name} on RiffDBTrackingStore"
        base_method = getattr(AbstractStore, method_name, None)
        if base_method is not None:
            assert method is not base_method, f"{method_name} must override AbstractStore"
        mcp_base = getattr(MCPServerRegistryMixin, method_name, None)
        if mcp_base is not None:
            assert method is not mcp_base, f"{method_name} must override MCPServerRegistryMixin"

    for name, _member in inspect.getmembers(SkillRegistryMixin, predicate=inspect.isfunction):
        if name.startswith("_"):
            continue
        method = getattr(RiffDBTrackingStore, name, None)
        assert callable(method), f"Missing {name} on RiffDBTrackingStore"
        base_method = getattr(SkillRegistryMixin, name, None)
        assert method is not base_method, f"{name} must override SkillRegistryMixin"


def test_gateway_and_scorer_methods_are_implemented() -> None:
    for name, _member in inspect.getmembers(GatewayStoreMixin, predicate=inspect.isfunction):
        if name.startswith("_"):
            continue
        method = getattr(RiffDBTrackingStore, name, None)
        assert callable(method), f"Missing {name} on RiffDBTrackingStore"
        base_method = getattr(GatewayStoreMixin, name, None)
        assert method is not base_method, f"{name} must override GatewayStoreMixin"

    for scorer_or_resolver_method in (
        "get_endpoint_config",
        "get_resource_endpoint_configs",
        "register_scorer",
        "get_scorer",
        "delete_scorer",
        "list_scorers",
        "list_scorers_across_experiments",
        "list_scorer_versions",
        "upsert_online_scoring_config",
        "get_online_scoring_configs",
        "get_active_online_scorers",
        "find_completed_sessions",
        "resolve_endpoint_in_scorer",
    ):
        method = getattr(RiffDBTrackingStore, scorer_or_resolver_method, None)
        assert callable(method), f"Missing {scorer_or_resolver_method} on RiffDBTrackingStore"
        base_abstract = getattr(AbstractStore, scorer_or_resolver_method, None)
        if base_abstract is not None:
            assert method is not base_abstract, (
                f"{scorer_or_resolver_method} must override AbstractStore"
            )


def test_job_store_and_mlflow_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    declared_job_methods = {
        name
        for name, member in inspect.getmembers(AbstractJobStore, predicate=inspect.isfunction)
        if getattr(member, "__isabstractmethod__", False)
    }
    assert len(declared_job_methods) == 19
    job_store = RiffDBJobStore("riffdb://mlflow-development")
    assert job_store.database == "mlflow-development"
    for method_name in declared_job_methods:
        method = getattr(RiffDBJobStore, method_name, None)
        assert callable(method)
        assert method is not getattr(AbstractJobStore, method_name, None)

    import mlflow.server.gateway_api as gateway_api
    import mlflow.server.handlers as handlers
    import mlflow.server.issue_merge_api as issue_merge_api
    import mlflow.server.jobs.utils as jobs_utils

    tracking_store = RiffDBTrackingStore("riffdb://mlflow-development", "s3://artifacts")
    gateway_api._validate_store(tracking_store)
    jobs_utils._check_requirements("riffdb://mlflow-development")

    monkeypatch.setattr(handlers, "_job_store", None)
    resolved_job_store = handlers._get_job_store("riffdb://mlflow-development")
    assert isinstance(resolved_job_store, RiffDBJobStore)
    assert resolved_job_store.database == "mlflow-development"

    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: tracking_store)
    server_info = handlers.build_server_info_payload()
    assert server_info["store_type"] == "SqlStore"

    resolved_calls: list[tuple[int, str]] = []

    def _fake_resolve(experiment_id: int, url: str) -> int:
        resolved_calls.append((experiment_id, url))
        return 1

    monkeypatch.setattr(tracking_store, "resolve_issues_for_merged_pull_request", _fake_resolve)
    monkeypatch.setattr(issue_merge_api, "_get_tracking_store", lambda: tracking_store)
    target = issue_merge_api._MergeTarget("https://github.com/org/repo", 42, True)
    issue_merge_api._resolve_target_issues(target, 7)
    assert resolved_calls == [(42, "https://github.com/org/repo/pull/7")]


def _resolve_required_riffdb_cli(repo_root: object) -> str:
    import os
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(str(repo_root))
    manifest = root / "riffdb.application.json"

    candidates: list[Path] = []
    env_bin = os.environ.get("RIFFDB_CLI_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    for sibling in (
        root.parent / "riffdb" / "target" / "release" / "riffdb",
        root.parent / "riffdb" / "target" / "debug" / "riffdb",
        Path("/tmp/riffdb-eval-worktree/target/release/riffdb"),
        Path("/tmp/riffdb-eval-worktree/target/debug/riffdb"),
    ):
        candidates.append(sibling)
    which_bin = shutil.which("riffdb")
    if which_bin:
        candidates.append(Path(which_bin))

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            res = subprocess.run(
                [str(candidate), "application", "lock", "--check", str(manifest)],
                cwd=root,
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                return str(candidate)
    raise AssertionError(
        "matching riffdb CLI (passing `application lock --check`) is required "
        "for packaging verification"
    )


def test_built_wheel_and_sdist_package_deployable_application_artifacts_without_repo_checkout(
    tmp_path: pytest.TempPathFactory,
) -> None:
    import os
    import stat
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    riffdb_bin = _resolve_required_riffdb_cli(repo_root)
    dist_dir = Path(tmp_path) / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["uv", "build", "--out-dir", str(dist_dir)],
        cwd=repo_root,
        check=True,
    )
    wheels = list(dist_dir.glob("riffdb_mlflow-*.whl"))
    sdists = list(dist_dir.glob("riffdb_mlflow-*.tar.gz"))
    assert len(wheels) == 1
    assert len(sdists) == 1

    # Also build a wheel from the sdist in isolation (no repo checkout available)
    # so both distributions are installed and exercised identically.
    sdist_wheel_dir = Path(tmp_path) / "sdist_wheel"
    sdist_wheel_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "build", "--wheel", str(sdists[0]), "--out-dir", str(sdist_wheel_dir)],
        cwd=tmp_path,
        check=True,
    )
    sdist_wheels = list(sdist_wheel_dir.glob("riffdb_mlflow-*.whl"))
    assert len(sdist_wheels) == 1

    def chmod_tree_readonly(root: Path) -> None:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False):
            p = Path(dirpath)
            for fname in filenames:
                fp = p / fname
                if not fp.is_symlink():
                    fp.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            for dname in dirnames:
                dp = p / dname
                if not dp.is_symlink():
                    dp.chmod(
                        stat.S_IRUSR
                        | stat.S_IXUSR
                        | stat.S_IRGRP
                        | stat.S_IXGRP
                        | stat.S_IROTH
                        | stat.S_IXOTH
                    )
        root.chmod(
            stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )

    def chmod_tree_writable(root: Path) -> None:
        if not root.exists():
            return
        for dirpath, dirnames, filenames in os.walk(root):
            p = Path(dirpath)
            if not p.is_symlink():
                p.chmod(stat.S_IRWXU)
            for dname in dirnames:
                dp = p / dname
                if not dp.is_symlink():
                    dp.chmod(stat.S_IRWXU)
            for fname in filenames:
                fp = p / fname
                if not fp.is_symlink():
                    fp.chmod(stat.S_IRUSR | stat.S_IWUSR)

    for dist_kind, wheel_path in (("wheel", wheels[0]), ("sdist", sdist_wheels[0])):
        clean_site = Path(tmp_path) / f"clean_site_{dist_kind}"
        with zipfile.ZipFile(wheel_path) as zf:
            zf.extractall(clean_site)

        # Make site-packages completely read-only BEFORE first import/invocation.
        chmod_tree_readonly(clean_site)
        try:
            env = {k: v for k, v in os.environ.items() if not k.startswith("RIFFDB_")}
            env["PYTHONPATH"] = str(clean_site)
            proc = subprocess.run(
                [sys.executable, "-m", "riffdb_mlflow.deployment"],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            deploy_dir = Path(proc.stdout.strip())
            assert deploy_dir.is_dir()
            # Must resolve directly inside the read-only site-packages without falling back to /tmp.
            assert clean_site.resolve() in deploy_dir.resolve().parents, (
                f"{dist_kind} fell back outside read-only site-packages: {deploy_dir}"
            )
            assert (deploy_dir / "riffdb.application.json").is_file()
            assert (deploy_dir / "riffdb.application.lock.json").is_file()
            assert (deploy_dir / "riffdb" / "contract.riff").is_file()
            assert (deploy_dir / "generated" / "riffdb.application.exact.json").is_file()
            assert (deploy_dir / "generated" / "riffdb.contract.bundle").is_file()
            assert (deploy_dir / "src" / "riffdb_mlflow" / "generated" / "client.py").is_file()

            # Validate directly against the read-only in-package deployment tree.
            subprocess.run(
                [riffdb_bin, "application", "check", str(deploy_dir / "riffdb.application.json")],
                cwd=tmp_path,
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    riffdb_bin,
                    "application",
                    "lock",
                    "--check",
                    str(deploy_dir / "riffdb.application.json"),
                ],
                cwd=tmp_path,
                env=env,
                check=True,
            )

            copied_dir = Path(tmp_path) / f"copied_deployment_{dist_kind}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "riffdb_mlflow.deployment",
                    "--copy-to",
                    str(copied_dir),
                ],
                cwd=tmp_path,
                env=env,
                check=True,
            )
            subprocess.run(
                [riffdb_bin, "application", "check", str(copied_dir / "riffdb.application.json")],
                cwd=tmp_path,
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    riffdb_bin,
                    "application",
                    "lock",
                    "--check",
                    str(copied_dir / "riffdb.application.json"),
                ],
                cwd=tmp_path,
                env=env,
                check=True,
            )
        finally:
            chmod_tree_writable(clean_site)


def test_deployment_extraction_refuses_symlinks_isolates_versions_and_supports_concurrency(
    tmp_path: pytest.TempPathFactory,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from riffdb_mlflow.deployment import (
        copy_deployment_tree,
        temporary_deployment_tree,
    )

    base = Path(tmp_path)

    # 1. Symlink destination directory must be refused without modifying target.
    victim_dir = base / "victim_dir"
    victim_dir.mkdir()
    victim_canary = victim_dir / "riffdb.application.json"
    victim_canary.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    symlink_dest = base / "symlink_dest"
    symlink_dest.symlink_to(victim_dir)
    with pytest.raises(ValueError, match="symlink"):
        copy_deployment_tree(symlink_dest)
    assert victim_canary.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 2. Existing directory containing a symlinked file or subdirectory must be refused.
    dir_with_symlink_file = base / "dir_with_symlink_file"
    dir_with_symlink_file.mkdir()
    victim_file = base / "victim_file.json"
    victim_file.write_text("SAFE_CONTENT", encoding="utf-8")
    (dir_with_symlink_file / "riffdb.application.json").symlink_to(victim_file)
    with pytest.raises(ValueError, match="symlink"):
        copy_deployment_tree(dir_with_symlink_file)
    assert victim_file.read_text(encoding="utf-8") == "SAFE_CONTENT"

    dir_with_symlink_subdir = base / "dir_with_symlink_subdir"
    dir_with_symlink_subdir.mkdir()
    (dir_with_symlink_subdir / "riffdb").symlink_to(victim_dir)
    with pytest.raises(ValueError, match="symlink"):
        copy_deployment_tree(dir_with_symlink_subdir)

    # 3. Private temporary deployment trees have explicit lifetime management and version isolation.
    with (
        temporary_deployment_tree(version_tag="0.3.0") as tree_v1,
        temporary_deployment_tree(version_tag="0.3.1") as tree_v2,
    ):
        assert tree_v1 != tree_v2
        assert "0.3.0" in tree_v1.name
        assert "0.3.1" in tree_v2.name
        assert (tree_v1.stat().st_mode & 0o777) == 0o700
        assert (tree_v2.stat().st_mode & 0o777) == 0o700
        assert (tree_v1 / "riffdb.application.lock.json").is_file()
        assert (tree_v2 / "riffdb.application.lock.json").is_file()
    assert not tree_v1.exists()
    assert not tree_v2.exists()

    # 4. Concurrent extraction into both shared and separate destinations is race-free.
    shared_dest = base / "concurrent_shared"
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(copy_deployment_tree, shared_dest) for _ in range(8)]
        results = [f.result() for f in futures]
    assert all(r == shared_dest.resolve() for r in results)
    assert (shared_dest / "riffdb.application.lock.json").is_file()
    assert (shared_dest / "src" / "riffdb_mlflow" / "generated" / "client.py").is_file()
