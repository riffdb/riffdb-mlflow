"""Compiled RiffDB implementation of the MLflow 3.18+ Skill Registry mixin."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from mlflow.entities.skill import (
    VALID_SKILL_STATUS_TRANSITIONS,
    RegistryIcon,
    Skill,
    SkillStatus,
)
from mlflow.entities.skill_source import SkillSourceType, build_source
from mlflow.entities.skill_version import SkillVersion
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_CONFLICT,
    RESOURCE_DOES_NOT_EXIST,
)
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking import NOT_SET, SEARCH_MAX_RESULTS_DEFAULT
from mlflow.store.tracking.skill_registry.artifact_paths import owned_skill_upload_path
from mlflow.store.tracking.skill_registry.constants import (
    SKILL_VERSION_DIGEST_LENGTH,
    SKILL_VERSION_SOURCE_MAX_LENGTH,
)
from mlflow.store.tracking.skill_registry_filter import paginate_results
from mlflow.store.tracking.skill_registry_pagination import (
    SkillRegistryPaginationToken,
    validate_max_results,
)
from mlflow.store.tracking.skill_registry_search_text import build_skill_search_text
from mlflow.utils.search_utils import (
    _SKILL_REGISTRY_TAG_COMPARATORS,
    SearchSkillUtils,
    SearchSkillVersionUtils,
    SearchUtils,
    _quote_keyword_fields,
)
from mlflow.utils.validation import (
    _validate_alias_name,
    _validate_alias_name_reserved,
    _validate_icon_payloads,
    _validate_organization_name,
    _validate_skill_name,
    _validate_skill_tag,
    _validate_skill_version,
)
from mlflow.utils.workspace_context import get_request_workspace
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from riffdb_mlflow._gateway_and_scorers import RiffDBGatewayAndScorerMixin
from riffdb_mlflow.generated.client import (
    CreateSkillEntityInput,
    CreateSkillEntitySkillCreated,
    CreateSkillEntitySkillExists,
    CreateSkillVersionEntityInput,
    CreateSkillVersionEntitySkillVersionCreated,
    CreateSkillVersionEntitySkillVersionExists,
    DeleteSkillEntityInput,
    DeleteSkillEntitySkillDeleted,
    DeleteSkillEntitySkillMissing,
    DeleteSkillVersionEntityInput,
    DeleteSkillVersionEntitySkillVersionDeleted,
    DeleteSkillVersionEntitySkillVersionMissing,
    GetSkillFound,
    GetSkillMissing,
    GetSkillParams,
    GetSkillVersionFound,
    GetSkillVersionMissing,
    GetSkillVersionParams,
    ListSkillVersionsBySkillFound,
    ListSkillVersionsBySkillParams,
    SearchSkillsFound,
    SearchSkillsParams,
    SkillEntity,
    SkillVersionEntity,
    UpsertSkillEntityInput,
    UpsertSkillEntitySkillUpserted,
    UpsertSkillVersionEntityInput,
    UpsertSkillVersionEntitySkillVersionUpserted,
)

_SCOPE = "global"
_NOT_SET: Any = NOT_SET
_VALID_FILTER_COMPARATORS = {"=", "!=", ">", ">=", "<", "<=", "LIKE", "ILIKE", "IN", "NOT IN"}


def _now_ms() -> int:
    return int(time.time() * 1000)


def _pack_json(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _unpack_str_dict(payload: bytes) -> dict[str, str]:
    if not payload:
        return {}
    loaded = json.loads(payload.decode("utf-8"))
    if isinstance(loaded, dict):
        return {str(k): str(v) for k, v in loaded.items()}
    return {}


def _unpack_int_dict(payload: bytes) -> dict[str, int]:
    if not payload:
        return {}
    loaded = json.loads(payload.decode("utf-8"))
    if isinstance(loaded, dict):
        return {str(k): int(v) for k, v in loaded.items()}
    return {}


def _unpack_icons(payload: bytes) -> list[RegistryIcon] | None:
    if not payload:
        return None
    loaded = json.loads(payload.decode("utf-8"))
    if loaded is None:
        return None
    if isinstance(loaded, list):
        return loaded
    return None


def _sql_like_to_regex(pattern: str, *, case_insensitive: bool) -> re.Pattern[str]:
    parts: list[str] = ["^"]
    for char in pattern:
        if char == "%":
            parts.append(".*")
        elif char == "_":
            parts.append(".")
        else:
            parts.append(re.escape(char))
    parts.append("$")
    flags = re.DOTALL | (re.IGNORECASE if case_insensitive else 0)
    return re.compile("".join(parts), flags)


def _compare_skill_value(actual: Any, comparator: str, expected: Any) -> bool:
    if actual is None:
        return False
    if comparator == "=":
        return bool(actual == expected)
    if comparator == "!=":
        return bool(actual != expected)
    if comparator == "<":
        return bool(actual < expected)
    if comparator == "<=":
        return bool(actual <= expected)
    if comparator == ">":
        return bool(actual > expected)
    if comparator == ">=":
        return bool(actual >= expected)
    if comparator == "LIKE":
        return (
            _sql_like_to_regex(str(expected), case_insensitive=False).match(str(actual)) is not None
        )
    if comparator == "ILIKE":
        return (
            _sql_like_to_regex(str(expected), case_insensitive=True).match(str(actual)) is not None
        )
    if comparator == "IN":
        if isinstance(expected, list | tuple | set):
            return actual in expected
        return False
    if comparator == "NOT IN":
        if isinstance(expected, list | tuple | set):
            return actual not in expected
        return False
    return False


def _parse_order_by_specs(
    order_by_list: list[str] | None,
    valid_keys: set[str],
    default_tiebreakers: list[tuple[str, bool]],
) -> list[tuple[str, bool]]:
    specs: list[tuple[str, bool]] = []
    observed: set[str] = set()
    if order_by_list:
        for order_by_clause in order_by_list:
            quoted = _quote_keyword_fields(order_by_clause)
            token_value, is_ascending = SearchUtils._parse_order_by_string(quoted)  # type: ignore[no-untyped-call]
            key = SearchUtils._trim_backticks(  # type: ignore[no-untyped-call]
                SearchUtils._strip_quotes(str(token_value).strip())  # type: ignore[no-untyped-call]
            )
            if key not in valid_keys:
                raise MlflowException.invalid_parameter_value(
                    f"Invalid order_by key '{key}'. Valid keys: {sorted(valid_keys)}"
                )
            if key in observed:
                raise MlflowException.invalid_parameter_value(f"Duplicate order_by field: '{key}'")
            observed.add(key)
            specs.append((key, bool(is_ascending)))
    for tb_key, tb_asc in default_tiebreakers:
        if tb_key not in observed:
            specs.append((tb_key, tb_asc))
    return specs


def _sort_with_nullable_keys(
    items: list[Any],
    specs: list[tuple[str, bool]],
    extractor: Any,
) -> list[Any]:
    result = list(items)
    for key, is_asc in reversed(specs):
        non_null = [item for item in result if extractor(item, key) is not None]
        nulls = [item for item in result if extractor(item, key) is None]

        def _sort_key(item: Any, k: str = key) -> Any:
            return extractor(item, k)

        non_null.sort(key=_sort_key, reverse=not is_asc)
        # SQLite/MySQL sort NULLs first for ASC and last for DESC; mirror deterministic ordering.
        result = (nulls + non_null) if is_asc else (non_null + nulls)
    return result


class RiffDBSkillRegistryMixin(RiffDBGatewayAndScorerMixin):
    """Compiled RiffDB implementation of the MLflow 3.18+ Skill Registry mixin."""

    CREATE_SKILL_VERSION_RETRIES = 3
    SKILL_SEARCH_TOKEN_SCOPE = "skills"
    SKILL_VERSION_SEARCH_TOKEN_SCOPE_PREFIX = "skill_versions"

    def _skill_client(self) -> Any:
        return self._application()  # type: ignore[attr-defined]

    @staticmethod
    def _active_skill_workspace() -> str:
        return get_request_workspace() or DEFAULT_WORKSPACE_NAME

    @staticmethod
    def _validate_skill_identity(name: str, organization: str) -> None:
        _validate_skill_name(name)  # type: ignore[no-untyped-call]
        _validate_organization_name(organization)  # type: ignore[no-untyped-call]

    @staticmethod
    def _validate_skill_version_source(
        source_type: str | None,
        source: str | None,
        ref: str | None,
        subpath: str | None,
        digest: str | None,
    ) -> None:
        try:
            parsed_source_type = SkillSourceType(source_type) if source_type is not None else None
        except (TypeError, ValueError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid Skill source type: {source_type!r}"
            ) from e

        for field_name, value in (
            ("source", source),
            ("ref", ref),
            ("subpath", subpath),
        ):
            if value is not None and (
                not isinstance(value, str) or len(value) > SKILL_VERSION_SOURCE_MAX_LENGTH
            ):
                raise MlflowException.invalid_parameter_value(
                    f"Skill version {field_name} must be a string of at most "
                    f"{SKILL_VERSION_SOURCE_MAX_LENGTH} characters."
                )

        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != SKILL_VERSION_DIGEST_LENGTH
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise MlflowException.invalid_parameter_value(
                "Skill version digest must be a "
                f"{SKILL_VERSION_DIGEST_LENGTH}-character lowercase hexadecimal string."
            )

        if ref is not None and parsed_source_type not in (None, SkillSourceType.GIT):
            raise MlflowException.invalid_parameter_value(
                "Skill version ref is only supported for Git sources."
            )

    @staticmethod
    def _validate_skill_version_status(status: str) -> str:
        try:
            parsed_status = SkillStatus(status)
        except (TypeError, ValueError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid SkillVersion status: {status!r}"
            ) from e

        if parsed_status not in (SkillStatus.ACTIVE, SkillStatus.DRAFT):
            raise MlflowException.invalid_parameter_value(
                "A newly created SkillVersion must have status 'active' or 'draft'."
            )
        return str(parsed_status.value)

    @staticmethod
    def _validate_skill_status_transition(current: SkillStatus, new: SkillStatus) -> None:
        allowed = VALID_SKILL_STATUS_TRANSITIONS.get(current, set())
        if new not in allowed:
            raise MlflowException(
                f"Invalid status transition from '{current}' to '{new}'. "
                f"Allowed transitions: {sorted(str(status) for status in allowed)}",
                error_code=INVALID_PARAMETER_VALUE,
            )

    @staticmethod
    def _page_token_offset(
        page_token: str | None,
        filter_string: str | None,
        order_by: list[str] | None,
        token_scope: str,
    ) -> int:
        if not page_token:
            return 0
        token = SkillRegistryPaginationToken.decode(page_token)
        token.validate(filter_string, order_by, token_scope)
        return int(token.offset)

    # --- Low-level RiffDB entity helpers ---

    def _get_skill_entity_optional(self, name: str, organization: str) -> SkillEntity | None:
        client = self._skill_client()
        res = client.get_skill(GetSkillParams(scope=_SCOPE, organization=organization, name=name))
        if isinstance(res.value, GetSkillMissing):
            return None
        if not isinstance(res.value, GetSkillFound):
            raise MlflowException("Invalid GetSkill response from RiffDB")
        row = res.value.skill
        return SkillEntity(
            scope=_SCOPE,
            organization=row.organization,
            name=row.name,
            description=row.description,
            packed_icons=row.packed_icons,
            packed_tags=row.packed_tags,
            packed_aliases=row.packed_aliases,
            created_by=row.created_by,
            last_updated_by=row.last_updated_by,
            created_at_ms=int(row.created_at_ms),
            last_updated_at_ms=int(row.last_updated_at_ms),
        )

    def _fetch_skill_entity(self, name: str, organization: str) -> SkillEntity:
        entity = self._get_skill_entity_optional(name, organization)
        if entity is None:
            raise MlflowException(
                f"Skill '{name}' not found in organization '{organization}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return entity

    def _list_all_skill_entities(self) -> list[SkillEntity]:
        client = self._skill_client()
        entities: list[SkillEntity] = []
        cursor: str | None = None
        while True:
            res = client.search_skills(SearchSkillsParams(scope=_SCOPE, limit=25, after=cursor))
            if not isinstance(res.value, SearchSkillsFound):
                raise MlflowException("Invalid SearchSkills response from RiffDB")
            for row in res.value.skills:
                entities.append(
                    SkillEntity(
                        scope=_SCOPE,
                        organization=row.organization,
                        name=row.name,
                        description=row.description,
                        packed_icons=row.packed_icons,
                        packed_tags=row.packed_tags,
                        packed_aliases=row.packed_aliases,
                        created_by=row.created_by,
                        last_updated_by=row.last_updated_by,
                        created_at_ms=int(row.created_at_ms),
                        last_updated_at_ms=int(row.last_updated_at_ms),
                    )
                )
            cursor = res.next_cursor
            if not cursor or not res.value.skills:
                break
        return entities

    def _create_skill_entity(self, entity: SkillEntity) -> SkillEntity:
        client = self._skill_client()
        res = client.create_skill_entity(
            CreateSkillEntityInput(
                request_id=str(uuid.uuid4()),
                organization=entity.organization,
                name=entity.name,
                description=entity.description,
                packed_icons=entity.packed_icons,
                packed_tags=entity.packed_tags,
                packed_aliases=entity.packed_aliases,
                created_by=entity.created_by,
                last_updated_by=entity.last_updated_by,
                created_at_ms=int(entity.created_at_ms),
                last_updated_at_ms=int(entity.last_updated_at_ms),
            )
        )
        if isinstance(res.outcome, CreateSkillEntitySkillExists):
            raise MlflowException(
                f"Skill '{entity.name}' already exists in organization '{entity.organization}'",
                error_code=RESOURCE_ALREADY_EXISTS,
            )
        if not isinstance(res.outcome, CreateSkillEntitySkillCreated):
            raise MlflowException("Invalid CreateSkillEntity response from RiffDB")
        return res.outcome.skill

    def _save_skill_entity(self, entity: SkillEntity) -> SkillEntity:
        client = self._skill_client()
        res = client.upsert_skill_entity(
            UpsertSkillEntityInput(
                request_id=str(uuid.uuid4()),
                organization=entity.organization,
                name=entity.name,
                description=entity.description,
                packed_icons=entity.packed_icons,
                packed_tags=entity.packed_tags,
                packed_aliases=entity.packed_aliases,
                created_by=entity.created_by,
                last_updated_by=entity.last_updated_by,
                created_at_ms=int(entity.created_at_ms),
                last_updated_at_ms=int(entity.last_updated_at_ms),
            )
        )
        if not isinstance(res.outcome, UpsertSkillEntitySkillUpserted):
            raise MlflowException("Invalid UpsertSkillEntity response from RiffDB")
        return res.outcome.skill

    def _get_skill_version_entity_optional(
        self, name: str, version: int, organization: str
    ) -> SkillVersionEntity | None:
        client = self._skill_client()
        res = client.get_skill_version(
            GetSkillVersionParams(
                scope=_SCOPE,
                organization=organization,
                name=name,
                skill_version=int(version),
            )
        )
        if isinstance(res.value, GetSkillVersionMissing):
            return None
        if not isinstance(res.value, GetSkillVersionFound):
            raise MlflowException("Invalid GetSkillVersion response from RiffDB")
        row = res.value.skill_version
        return SkillVersionEntity(
            scope=_SCOPE,
            organization=row.organization,
            name=row.name,
            skill_version=int(row.skill_version),
            source_type=row.source_type,
            source_uri=row.source_uri,
            git_ref=row.git_ref,
            subpath=row.subpath,
            digest=row.digest,
            status=row.status,
            packed_tags=row.packed_tags,
            created_by=row.created_by,
            last_updated_by=row.last_updated_by,
            created_at_ms=int(row.created_at_ms),
            last_updated_at_ms=int(row.last_updated_at_ms),
        )

    def _fetch_skill_version_entity(
        self,
        name: str,
        version: int,
        organization: str,
        *,
        include_deleted: bool = False,
    ) -> SkillVersionEntity:
        entity = self._get_skill_version_entity_optional(name, version, organization)
        if entity is None or (not include_deleted and entity.status == SkillStatus.DELETED.value):
            raise MlflowException(
                f"Skill version '{name}' version '{version}' not found",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return entity

    def _list_skill_version_entities(
        self, name: str, organization: str, *, include_deleted: bool = False
    ) -> list[SkillVersionEntity]:
        client = self._skill_client()
        entities: list[SkillVersionEntity] = []
        cursor: str | None = None
        while True:
            res = client.list_skill_versions_by_skill(
                ListSkillVersionsBySkillParams(
                    scope=_SCOPE,
                    organization=organization,
                    name=name,
                    limit=25,
                    after=cursor,
                )
            )
            if not isinstance(res.value, ListSkillVersionsBySkillFound):
                raise MlflowException("Invalid ListSkillVersionsBySkill response from RiffDB")
            for row in res.value.versions:
                if not include_deleted and row.status == SkillStatus.DELETED.value:
                    continue
                entities.append(
                    SkillVersionEntity(
                        scope=_SCOPE,
                        organization=row.organization,
                        name=row.name,
                        skill_version=int(row.skill_version),
                        source_type=row.source_type,
                        source_uri=row.source_uri,
                        git_ref=row.git_ref,
                        subpath=row.subpath,
                        digest=row.digest,
                        status=row.status,
                        packed_tags=row.packed_tags,
                        created_by=row.created_by,
                        last_updated_by=row.last_updated_by,
                        created_at_ms=int(row.created_at_ms),
                        last_updated_at_ms=int(row.last_updated_at_ms),
                    )
                )
            cursor = res.next_cursor
            if not cursor or not res.value.versions:
                break
        return entities

    def _create_skill_version_entity(self, entity: SkillVersionEntity) -> SkillVersionEntity:
        client = self._skill_client()
        res = client.create_skill_version_entity(
            CreateSkillVersionEntityInput(
                request_id=str(uuid.uuid4()),
                organization=entity.organization,
                name=entity.name,
                skill_version=int(entity.skill_version),
                source_type=entity.source_type,
                source_uri=entity.source_uri,
                git_ref=entity.git_ref,
                subpath=entity.subpath,
                digest=entity.digest,
                status=entity.status,
                packed_tags=entity.packed_tags,
                created_by=entity.created_by,
                last_updated_by=entity.last_updated_by,
                created_at_ms=int(entity.created_at_ms),
                last_updated_at_ms=int(entity.last_updated_at_ms),
            )
        )
        if isinstance(res.outcome, CreateSkillVersionEntitySkillVersionExists):
            raise MlflowException(
                f"Skill version '{entity.name}' version '{entity.skill_version}' already exists",
                error_code=RESOURCE_ALREADY_EXISTS,
            )
        if not isinstance(res.outcome, CreateSkillVersionEntitySkillVersionCreated):
            raise MlflowException("Invalid CreateSkillVersionEntity response from RiffDB")
        return res.outcome.skill_version

    def _save_skill_version_entity(self, entity: SkillVersionEntity) -> SkillVersionEntity:
        client = self._skill_client()
        res = client.upsert_skill_version_entity(
            UpsertSkillVersionEntityInput(
                request_id=str(uuid.uuid4()),
                organization=entity.organization,
                name=entity.name,
                skill_version=int(entity.skill_version),
                source_type=entity.source_type,
                source_uri=entity.source_uri,
                git_ref=entity.git_ref,
                subpath=entity.subpath,
                digest=entity.digest,
                status=entity.status,
                packed_tags=entity.packed_tags,
                created_by=entity.created_by,
                last_updated_by=entity.last_updated_by,
                created_at_ms=int(entity.created_at_ms),
                last_updated_at_ms=int(entity.last_updated_at_ms),
            )
        )
        if not isinstance(res.outcome, UpsertSkillVersionEntitySkillVersionUpserted):
            raise MlflowException("Invalid UpsertSkillVersionEntity response from RiffDB")
        return res.outcome.skill_version

    @staticmethod
    def _resolve_latest_skill_version_entity(
        versions: list[SkillVersionEntity],
    ) -> SkillVersionEntity | None:
        non_deleted = [v for v in versions if v.status != SkillStatus.DELETED.value]
        if not non_deleted:
            return None
        return min(
            non_deleted,
            key=lambda v: (
                0 if v.status == SkillStatus.ACTIVE.value else 1,
                -int(v.skill_version),
            ),
        )

    def _skill_entity_to_mlflow(
        self,
        entity: SkillEntity,
        versions: list[SkillVersionEntity] | None = None,
    ) -> Skill:
        resolved_versions = (
            versions
            if versions is not None
            else self._list_skill_version_entities(entity.name, entity.organization)
        )
        latest = self._resolve_latest_skill_version_entity(resolved_versions)
        resolved_status = SkillStatus(latest.status) if latest is not None else None
        resolved_source_type = (
            SkillSourceType(latest.source_type)
            if latest is not None and latest.source_type is not None
            else None
        )
        return Skill(
            name=entity.name,
            organization=entity.organization,
            description=entity.description,
            icons=_unpack_icons(entity.packed_icons),
            workspace=self._active_skill_workspace(),
            status=resolved_status,
            tags=_unpack_str_dict(entity.packed_tags),
            aliases=_unpack_int_dict(entity.packed_aliases),
            latest_version=int(latest.skill_version) if latest is not None else None,
            source_type=resolved_source_type,
            created_by=entity.created_by,
            last_updated_by=entity.last_updated_by,
            creation_timestamp=int(entity.created_at_ms),
            last_updated_timestamp=int(entity.last_updated_at_ms),
        )

    def _skill_version_entity_to_mlflow(
        self,
        entity: SkillVersionEntity,
        *,
        alias_names: list[str] | None = None,
        parent: SkillEntity | None = None,
    ) -> SkillVersion:
        resolved_aliases = alias_names
        if resolved_aliases is None:
            parent_entity = (
                parent
                if parent is not None
                else self._get_skill_entity_optional(entity.name, entity.organization)
            )
            if parent_entity is not None:
                aliases_map = _unpack_int_dict(parent_entity.packed_aliases)
                resolved_aliases = [
                    alias
                    for alias, ver in aliases_map.items()
                    if int(ver) == int(entity.skill_version)
                ]
            else:
                resolved_aliases = []
        source_type = (
            SkillSourceType(entity.source_type) if entity.source_type is not None else None
        )
        return SkillVersion(
            name=entity.name,
            version=int(entity.skill_version),
            organization=entity.organization,
            source=build_source(source_type, entity.source_uri, entity.git_ref, entity.subpath),
            source_type=source_type,
            digest=entity.digest,
            status=SkillStatus(entity.status),
            tags=_unpack_str_dict(entity.packed_tags),
            aliases=resolved_aliases,
            workspace=self._active_skill_workspace(),
            created_by=entity.created_by,
            last_updated_by=entity.last_updated_by,
            creation_timestamp=int(entity.created_at_ms),
            last_updated_timestamp=int(entity.last_updated_at_ms),
        )

    def _strip_aliases_for_skill_version(self, name: str, organization: str, version: int) -> None:
        parent = self._get_skill_entity_optional(name, organization)
        if parent is None:
            return
        aliases_map = _unpack_int_dict(parent.packed_aliases)
        kept = {k: v for k, v in aliases_map.items() if int(v) != int(version)}
        if len(kept) == len(aliases_map):
            return
        self._save_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=parent.organization,
                name=parent.name,
                description=parent.description,
                packed_icons=parent.packed_icons,
                packed_tags=parent.packed_tags,
                packed_aliases=_pack_json(kept),
                created_by=parent.created_by,
                last_updated_by=parent.last_updated_by,
                created_at_ms=int(parent.created_at_ms),
                last_updated_at_ms=int(parent.last_updated_at_ms),
            )
        )

    def _ensure_skill_parent(
        self,
        name: str,
        organization: str,
        *,
        created_by: str | None = None,
        expected_parent_exists: bool | None = None,
    ) -> SkillEntity:
        existing = self._get_skill_entity_optional(name, organization)
        if expected_parent_exists is not None and (existing is not None) != expected_parent_exists:
            raise MlflowException(
                (
                    f"Skill '{name}' no longer exists; this registration expected to update it."
                    if expected_parent_exists
                    else f"Skill '{name}' already exists; this registration expected to create it."
                ),
                RESOURCE_CONFLICT,
            )
        if existing is not None:
            return existing
        now = _now_ms()
        return self._create_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=organization,
                name=name,
                description=None,
                packed_icons=b"",
                packed_tags=_pack_json({}),
                packed_aliases=_pack_json({}),
                created_by=created_by,
                last_updated_by=created_by,
                created_at_ms=now,
                last_updated_at_ms=now,
            )
        )

    # --- Public SkillRegistryMixin methods (20 methods) ---

    def create_skill(
        self,
        name: str,
        organization: str = "",
        description: str | None = None,
        icons: list[RegistryIcon] | None = None,
        created_by: str | None = None,
    ) -> Skill:
        self._validate_skill_identity(name, organization)
        _validate_icon_payloads(icons, "icons")
        now = _now_ms()
        saved = self._create_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=organization,
                name=name,
                description=description,
                packed_icons=_pack_json(icons) if icons is not None else b"",
                packed_tags=_pack_json({}),
                packed_aliases=_pack_json({}),
                created_by=created_by,
                last_updated_by=created_by,
                created_at_ms=now,
                last_updated_at_ms=now,
            )
        )
        return self._skill_entity_to_mlflow(saved, versions=[])

    def get_skill(self, name: str, organization: str = "") -> Skill:
        self._validate_skill_identity(name, organization)
        return self._skill_entity_to_mlflow(self._fetch_skill_entity(name, organization))

    def update_skill(
        self,
        name: str,
        organization: str = "",
        description: str | None = _NOT_SET,
        icons: list[RegistryIcon] | None = _NOT_SET,
        last_updated_by: str | None = None,
    ) -> Skill:
        self._validate_skill_identity(name, organization)
        if icons is not _NOT_SET:
            _validate_icon_payloads(icons, "icons")
        existing = self._fetch_skill_entity(name, organization)
        resolved_description = description if description is not _NOT_SET else existing.description
        resolved_icons = (
            (_pack_json(icons) if icons is not None else b"")
            if icons is not _NOT_SET
            else existing.packed_icons
        )
        saved = self._save_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=existing.organization,
                name=existing.name,
                description=resolved_description,
                packed_icons=resolved_icons,
                packed_tags=existing.packed_tags,
                packed_aliases=existing.packed_aliases,
                created_by=existing.created_by,
                last_updated_by=last_updated_by,
                created_at_ms=int(existing.created_at_ms),
                last_updated_at_ms=_now_ms(),
            )
        )
        return self._skill_entity_to_mlflow(saved)

    def delete_skill(self, name: str, organization: str = "") -> None:
        self.delete_skill_and_collect_artifacts(name, organization)

    def delete_skill_and_collect_artifacts(self, name: str, organization: str = "") -> list[str]:
        self._validate_skill_identity(name, organization)
        self._fetch_skill_entity(name, organization)
        versions = self._list_skill_version_entities(name, organization, include_deleted=True)
        owned_paths = [
            path
            for version in versions
            if (
                path := owned_skill_upload_path(
                    name=version.name,
                    organization=version.organization,
                    source_type=version.source_type,
                    source=version.source_uri,
                    subpath=version.subpath,
                )
            )
        ]
        client = self._skill_client()
        for version in versions:
            ver_res = client.delete_skill_version_entity(
                DeleteSkillVersionEntityInput(
                    request_id=str(uuid.uuid4()),
                    organization=organization,
                    name=name,
                    skill_version=int(version.skill_version),
                )
            )
            if not isinstance(
                ver_res.outcome,
                DeleteSkillVersionEntitySkillVersionDeleted
                | DeleteSkillVersionEntitySkillVersionMissing,
            ):
                raise MlflowException("Invalid DeleteSkillVersionEntity response from RiffDB")
        skill_res = client.delete_skill_entity(
            DeleteSkillEntityInput(
                request_id=str(uuid.uuid4()),
                organization=organization,
                name=name,
            )
        )
        if isinstance(skill_res.outcome, DeleteSkillEntitySkillMissing):
            raise MlflowException(
                f"Skill '{name}' not found in organization '{organization}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        if not isinstance(skill_res.outcome, DeleteSkillEntitySkillDeleted):
            raise MlflowException("Invalid DeleteSkillEntity response from RiffDB")
        return owned_paths

    def search_skills(
        self,
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
        include_skill_identities: list[tuple[str, str]] | None = None,
        exclude_skill_identities: list[tuple[str, str]] | None = None,
    ) -> PagedList[Skill]:
        validate_max_results(max_results)
        token_scope = f"workspace:{self._active_skill_workspace()}:{self.SKILL_SEARCH_TOKEN_SCOPE}"
        offset = self._page_token_offset(page_token, filter_string, order_by, token_scope)
        parsed_filters = SearchSkillUtils.parse_search_filter(filter_string)  # type: ignore[no-untyped-call]
        order_specs = _parse_order_by_specs(
            order_by,
            valid_keys=set(SearchSkillUtils.VALID_SEARCH_ATTRIBUTE_KEYS),
            default_tiebreakers=[("organization", True), ("name", True)],
        )

        include_set = (
            set(include_skill_identities) if include_skill_identities is not None else None
        )
        exclude_set = set(exclude_skill_identities) if exclude_skill_identities else None

        matched: list[tuple[Skill, str]] = []
        for entity in self._list_all_skill_entities():
            identity = (entity.organization, entity.name)
            if include_set is not None and identity not in include_set:
                continue
            if exclude_set is not None and identity in exclude_set:
                continue
            skill = self._skill_entity_to_mlflow(entity)
            search_text = build_skill_search_text(name=skill.name, description=skill.description)
            attr_map: dict[str, Any] = {
                "name": skill.name,
                "organization": skill.organization,
                "description": skill.description,
                "search_text": search_text,
                "status": skill.status.value if skill.status is not None else None,
                "source_type": (skill.source_type.value if skill.source_type is not None else None),
                "created_at": skill.creation_timestamp,
                "last_updated_at": skill.last_updated_timestamp,
            }
            if not self._matches_skill_filters(parsed_filters, attr_map, skill.tags):
                continue
            matched.append((skill, search_text))

        def _extract(pair: tuple[Skill, str], key: str) -> Any:
            skill, search_text = pair
            if key == "name":
                return skill.name
            if key == "organization":
                return skill.organization
            if key == "description":
                return skill.description
            if key == "search_text":
                return search_text
            if key == "status":
                return skill.status.value if skill.status is not None else None
            if key == "source_type":
                return skill.source_type.value if skill.source_type is not None else None
            if key == "created_at":
                return skill.creation_timestamp
            if key == "last_updated_at":
                return skill.last_updated_timestamp
            return None

        sorted_pairs = _sort_with_nullable_keys(matched, order_specs, _extract)
        page_slice = [pair[0] for pair in sorted_pairs[offset : offset + max_results + 1]]
        return paginate_results(
            page_slice,
            max_results=max_results,
            offset=offset,
            filter_string=filter_string,
            order_by=order_by,
            query_scope=token_scope,
        )

    @staticmethod
    def _matches_skill_filters(
        parsed_filters: list[dict[str, Any]],
        attr_map: dict[str, Any],
        tags: dict[str, str],
    ) -> bool:
        for flt in parsed_filters:
            type_ = str(flt["type"])
            key = str(flt["key"])
            comparator = str(flt["comparator"]).upper()
            value = flt["value"]
            if type_ == "attribute":
                if comparator not in _VALID_FILTER_COMPARATORS:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid comparator '{comparator}' for attribute '{key}'."
                    )
                if key not in attr_map:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid filter attribute '{key}'."
                    )
                if not _compare_skill_value(attr_map[key], comparator, value):
                    return False
            elif type_ == "tag":
                if comparator not in _SKILL_REGISTRY_TAG_COMPARATORS:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid comparator '{comparator}' for tag '{key}'."
                    )
                if key not in tags:
                    return False
                if not _compare_skill_value(tags[key], comparator, value):
                    return False
            else:
                raise MlflowException.invalid_parameter_value(f"Invalid filter type '{type_}'.")
        return True

    def create_skill_version(
        self,
        name: str,
        organization: str = "",
        source_type: str | None = None,
        source: str | None = None,
        ref: str | None = None,
        subpath: str | None = None,
        digest: str | None = None,
        status: str = SkillStatus.ACTIVE.value,
        created_by: str | None = None,
        expected_parent_exists: bool | None = None,
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        self._validate_skill_version_source(source_type, source, ref, subpath, digest)
        validated_status = self._validate_skill_version_status(status)

        parent = self._ensure_skill_parent(
            name,
            organization,
            created_by=created_by,
            expected_parent_exists=expected_parent_exists,
        )
        for _attempt in range(self.CREATE_SKILL_VERSION_RETRIES):
            existing_versions = self._list_skill_version_entities(
                name, organization, include_deleted=True
            )
            next_version = max((int(v.skill_version) for v in existing_versions), default=0) + 1
            _validate_skill_version(next_version)  # type: ignore[no-untyped-call]
            now = _now_ms()
            try:
                saved = self._create_skill_version_entity(
                    SkillVersionEntity(
                        scope=_SCOPE,
                        organization=organization,
                        name=name,
                        skill_version=next_version,
                        source_type=source_type,
                        source_uri=source,
                        git_ref=ref,
                        subpath=subpath,
                        digest=digest,
                        status=validated_status,
                        packed_tags=_pack_json({}),
                        created_by=created_by,
                        last_updated_by=created_by,
                        created_at_ms=now,
                        last_updated_at_ms=now,
                    )
                )
                return self._skill_version_entity_to_mlflow(saved, parent=parent)
            except MlflowException as e:
                if e.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
        raise MlflowException(
            f"Skill version creation error (name={name}, organization={organization}). "
            f"Giving up after {self.CREATE_SKILL_VERSION_RETRIES} attempts.",
            error_code=RESOURCE_ALREADY_EXISTS,
        )

    def bulk_register_skills(
        self,
        skill_definitions: list[dict[str, Any]],
        organization: str = "",
        created_by: str | None = None,
        expected_parent_exists: dict[str, bool] | None = None,
    ) -> list[SkillVersion]:
        if not isinstance(skill_definitions, list) or not skill_definitions:
            raise MlflowException.invalid_parameter_value(
                "Skill definitions must be a nonempty list."
            )
        definitions: dict[str, dict[str, Any]] = {}
        repository_ref: tuple[str | None, str | None] | None = None
        batch_status: str | None = None
        for definition in skill_definitions:
            if not isinstance(definition, dict) or not isinstance(definition.get("name"), str):
                raise MlflowException.invalid_parameter_value(
                    "Each Skill definition must supply a name."
                )
            name = definition["name"]
            self._validate_skill_identity(name, organization)
            definition_status = self._validate_skill_version_status(
                str(definition.get("status", SkillStatus.ACTIVE.value))
            )
            if batch_status is not None and definition_status != batch_status:
                raise MlflowException.invalid_parameter_value(
                    "Bulk registration requires the same status for every Skill."
                )
            batch_status = definition_status
            fields: dict[str, Any] = {
                field: definition.get(field) for field in ("source", "ref", "subpath", "digest")
            }
            from mlflow.genai.skill_content.paths import normalize_subpath

            fields["subpath"] = normalize_subpath(fields["subpath"])
            source_type = definition.get("source_type", SkillSourceType.GIT.value)
            self._validate_skill_version_source(
                source_type,
                fields["source"],
                fields["ref"],
                fields["subpath"],
                fields["digest"],
            )
            if (
                source_type != SkillSourceType.GIT.value
                or not fields["source"]
                or not fields["digest"]
            ):
                raise MlflowException.invalid_parameter_value(
                    "Bulk registration requires a Git source and digest for every Skill."
                )
            if name in definitions:
                raise MlflowException.invalid_parameter_value(f"Duplicate Skill name: {name!r}.")
            identity = (fields["source"], fields["ref"])
            if repository_ref is not None and repository_ref != identity:
                raise MlflowException.invalid_parameter_value(
                    "Bulk registration requires the same Git repository and ref for every Skill."
                )
            repository_ref = identity
            definitions[name] = {"source_type": source_type, **fields}

        assert batch_status is not None
        names = sorted(definitions)

        # Verify all expected_parent_exists preconditions before performing any mutation.
        existing_parents: dict[str, SkillEntity | None] = {}
        for name in names:
            parent = self._get_skill_entity_optional(name, organization)
            existing_parents[name] = parent
            expected = expected_parent_exists.get(name) if expected_parent_exists else None
            if expected is not None and (parent is not None) != expected:
                msg = (
                    f"Skill '{name}' no longer exists; this registration expected to update it."
                    if expected
                    else f"Skill '{name}' already exists; this registration expected to create it."
                )
                raise MlflowException(msg, RESOURCE_CONFLICT)

        results: dict[str, SkillVersion] = {}
        for name in names:
            parent = existing_parents[name]
            if parent is None:
                parent = self._ensure_skill_parent(
                    name,
                    organization,
                    created_by=created_by,
                    expected_parent_exists=None,
                )
            fields = definitions[name]
            all_versions = self._list_skill_version_entities(
                name, organization, include_deleted=True
            )
            non_deleted_desc = sorted(
                (v for v in all_versions if v.status != SkillStatus.DELETED.value),
                key=lambda v: int(v.skill_version),
                reverse=True,
            )
            match = next(
                (
                    candidate
                    for candidate in non_deleted_desc
                    if candidate.source_type == fields["source_type"]
                    and candidate.source_uri == fields["source"]
                    and candidate.git_ref == fields["ref"]
                    and candidate.subpath == fields["subpath"]
                    and candidate.digest == fields["digest"]
                ),
                None,
            )
            if match is not None:
                results[name] = self._skill_version_entity_to_mlflow(match, parent=parent)
                continue
            next_version = max((int(v.skill_version) for v in all_versions), default=0) + 1
            now = _now_ms()
            saved = self._create_skill_version_entity(
                SkillVersionEntity(
                    scope=_SCOPE,
                    organization=organization,
                    name=name,
                    skill_version=next_version,
                    source_type=fields["source_type"],
                    source_uri=fields["source"],
                    git_ref=fields["ref"],
                    subpath=fields["subpath"],
                    digest=fields["digest"],
                    status=batch_status,
                    packed_tags=_pack_json({}),
                    created_by=created_by,
                    last_updated_by=created_by,
                    created_at_ms=now,
                    last_updated_at_ms=now,
                )
            )
            results[name] = self._skill_version_entity_to_mlflow(saved, parent=parent)

        return [results[name] for name in definitions]

    def get_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)  # type: ignore[no-untyped-call]
        entity = self._fetch_skill_version_entity(name, version, organization)
        return self._skill_version_entity_to_mlflow(entity)

    def search_skill_versions(
        self,
        name: str,
        organization: str = "",
        filter_string: str | None = None,
        max_results: int = SEARCH_MAX_RESULTS_DEFAULT,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[SkillVersion]:
        self._validate_skill_identity(name, organization)
        validate_max_results(max_results)
        token_scope = (
            f"workspace:{self._active_skill_workspace()}:"
            f"{self.SKILL_VERSION_SEARCH_TOKEN_SCOPE_PREFIX}:{organization}/{name}"
        )
        offset = self._page_token_offset(page_token, filter_string, order_by, token_scope)
        parsed_filters = SearchSkillVersionUtils.parse_search_filter(filter_string)  # type: ignore[no-untyped-call]
        order_specs = _parse_order_by_specs(
            order_by,
            valid_keys=set(SearchSkillVersionUtils.VALID_SEARCH_ATTRIBUTE_KEYS),
            default_tiebreakers=[("version", True)],
        )

        parent = self._get_skill_entity_optional(name, organization)
        versions = self._list_skill_version_entities(name, organization, include_deleted=False)
        matched: list[SkillVersion] = []
        for ver_entity in versions:
            sv = self._skill_version_entity_to_mlflow(ver_entity, parent=parent)
            attr_map: dict[str, Any] = {
                "status": sv.status.value,
                "organization": sv.organization,
                "source_type": sv.source_type.value if sv.source_type is not None else None,
                "digest": sv.digest,
                "version": sv.version,
                "created_at": sv.creation_timestamp,
                "last_updated_at": sv.last_updated_timestamp,
            }
            if not self._matches_skill_filters(parsed_filters, attr_map, sv.tags):
                continue
            matched.append(sv)

        def _extract(sv: SkillVersion, key: str) -> Any:
            if key == "status":
                return sv.status.value
            if key == "organization":
                return sv.organization
            if key == "source_type":
                return sv.source_type.value if sv.source_type is not None else None
            if key == "digest":
                return sv.digest
            if key == "version":
                return sv.version
            if key == "created_at":
                return sv.creation_timestamp
            if key == "last_updated_at":
                return sv.last_updated_timestamp
            return None

        sorted_versions = _sort_with_nullable_keys(matched, order_specs, _extract)
        page_slice = sorted_versions[offset : offset + max_results + 1]
        return paginate_results(
            page_slice,
            max_results=max_results,
            offset=offset,
            filter_string=filter_string,
            order_by=order_by,
            query_scope=token_scope,
        )

    def update_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
        status: SkillStatus | str | None = _NOT_SET,
        last_updated_by: str | None = None,
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)  # type: ignore[no-untyped-call]
        if status is None:
            raise MlflowException.invalid_parameter_value(
                "status cannot be null; omit the field to leave it unchanged"
            )
        existing = self._fetch_skill_version_entity(name, version, organization)
        current_status = SkillStatus(existing.status)
        if status is _NOT_SET:
            return self._skill_version_entity_to_mlflow(existing)

        try:
            new_status = SkillStatus(status)
        except (TypeError, ValueError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid SkillVersion status: {status!r}"
            ) from e
        self._validate_skill_status_transition(current_status, new_status)

        saved = self._save_skill_version_entity(
            SkillVersionEntity(
                scope=_SCOPE,
                organization=existing.organization,
                name=existing.name,
                skill_version=int(existing.skill_version),
                source_type=existing.source_type,
                source_uri=existing.source_uri,
                git_ref=existing.git_ref,
                subpath=existing.subpath,
                digest=existing.digest,
                status=new_status.value,
                packed_tags=existing.packed_tags,
                created_by=existing.created_by,
                last_updated_by=last_updated_by,
                created_at_ms=int(existing.created_at_ms),
                last_updated_at_ms=_now_ms(),
            )
        )
        if new_status is SkillStatus.DELETED:
            self._strip_aliases_for_skill_version(name, organization, version)
            return self._skill_version_entity_to_mlflow(saved, alias_names=[])
        return self._skill_version_entity_to_mlflow(saved)

    def delete_skill_version(
        self,
        name: str,
        version: int,
        organization: str = "",
        last_updated_by: str | None = None,
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)  # type: ignore[no-untyped-call]
        existing = self._fetch_skill_version_entity(
            name, version, organization, include_deleted=True
        )
        current_status = SkillStatus(existing.status)
        if current_status is SkillStatus.DELETED:
            raise MlflowException(
                f"Skill version '{name}' version '{version}' not found",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        self._validate_skill_status_transition(current_status, SkillStatus.DELETED)
        self._save_skill_version_entity(
            SkillVersionEntity(
                scope=_SCOPE,
                organization=existing.organization,
                name=existing.name,
                skill_version=int(existing.skill_version),
                source_type=existing.source_type,
                source_uri=existing.source_uri,
                git_ref=existing.git_ref,
                subpath=existing.subpath,
                digest=existing.digest,
                status=SkillStatus.DELETED.value,
                packed_tags=existing.packed_tags,
                created_by=existing.created_by,
                last_updated_by=last_updated_by,
                created_at_ms=int(existing.created_at_ms),
                last_updated_at_ms=_now_ms(),
            )
        )
        self._strip_aliases_for_skill_version(name, organization, version)

    def get_latest_skill_version(
        self,
        name: str,
        organization: str = "",
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        parent = self._fetch_skill_entity(name, organization)
        versions = self._list_skill_version_entities(name, organization, include_deleted=False)
        latest = self._resolve_latest_skill_version_entity(versions)
        if latest is None:
            raise MlflowException(
                f"No resolved latest version found for skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return self._skill_version_entity_to_mlflow(latest, parent=parent)

    def get_skill_version_by_alias(
        self,
        name: str,
        alias: str,
        organization: str = "",
    ) -> SkillVersion:
        self._validate_skill_identity(name, organization)
        if isinstance(alias, str) and alias.lower() == "latest":
            return self.get_latest_skill_version(name, organization)
        _validate_alias_name(alias, resource_type="Skill")  # type: ignore[no-untyped-call]
        _validate_alias_name_reserved(alias)  # type: ignore[no-untyped-call]

        parent = self._get_skill_entity_optional(name, organization)
        if parent is None:
            raise MlflowException(
                f"Alias '{alias}' not found for skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        aliases_map = _unpack_int_dict(parent.packed_aliases)
        target_version = aliases_map.get(alias)
        if target_version is None:
            raise MlflowException(
                f"Alias '{alias}' not found for skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        version_entity = self._get_skill_version_entity_optional(name, target_version, organization)
        if version_entity is None or version_entity.status == SkillStatus.DELETED.value:
            raise MlflowException(
                f"Alias '{alias}' for skill '{name}' points to a missing or deleted version",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return self._skill_version_entity_to_mlflow(version_entity, parent=parent)

    def set_skill_alias(
        self,
        name: str,
        alias: str,
        version: int,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)  # type: ignore[no-untyped-call]
        _validate_alias_name(alias, resource_type="Skill")  # type: ignore[no-untyped-call]
        _validate_alias_name_reserved(alias)  # type: ignore[no-untyped-call]
        version_entity = self._get_skill_version_entity_optional(name, version, organization)
        if version_entity is None or version_entity.status == SkillStatus.DELETED.value:
            raise MlflowException(
                f"Skill version '{name}' version '{version}' not found or is deleted",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        parent = self._fetch_skill_entity(name, organization)
        aliases_map = _unpack_int_dict(parent.packed_aliases)
        aliases_map[alias] = int(version)
        self._save_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=parent.organization,
                name=parent.name,
                description=parent.description,
                packed_icons=parent.packed_icons,
                packed_tags=parent.packed_tags,
                packed_aliases=_pack_json(aliases_map),
                created_by=parent.created_by,
                last_updated_by=parent.last_updated_by,
                created_at_ms=int(parent.created_at_ms),
                last_updated_at_ms=int(parent.last_updated_at_ms),
            )
        )

    def delete_skill_alias(
        self,
        name: str,
        alias: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        if isinstance(alias, str) and alias.lower() == "latest":
            raise MlflowException(
                "The 'latest' alias is resolved automatically and cannot be deleted",
                error_code=INVALID_PARAMETER_VALUE,
            )
        _validate_alias_name(alias, resource_type="Skill")  # type: ignore[no-untyped-call]
        _validate_alias_name_reserved(alias)  # type: ignore[no-untyped-call]
        parent = self._get_skill_entity_optional(name, organization)
        if parent is None:
            raise MlflowException(
                f"Alias '{alias}' not found on skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        aliases_map = _unpack_int_dict(parent.packed_aliases)
        if alias not in aliases_map:
            raise MlflowException(
                f"Alias '{alias}' not found on skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        del aliases_map[alias]
        self._save_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=parent.organization,
                name=parent.name,
                description=parent.description,
                packed_icons=parent.packed_icons,
                packed_tags=parent.packed_tags,
                packed_aliases=_pack_json(aliases_map),
                created_by=parent.created_by,
                last_updated_by=parent.last_updated_by,
                created_at_ms=int(parent.created_at_ms),
                last_updated_at_ms=int(parent.last_updated_at_ms),
            )
        )

    def set_skill_tag(
        self,
        name: str,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        tag = _validate_skill_tag(key, value)  # type: ignore[no-untyped-call]
        parent = self._fetch_skill_entity(name, organization)
        tags_map = _unpack_str_dict(parent.packed_tags)
        tags_map[tag.key] = tag.value
        self._save_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=parent.organization,
                name=parent.name,
                description=parent.description,
                packed_icons=parent.packed_icons,
                packed_tags=_pack_json(tags_map),
                packed_aliases=parent.packed_aliases,
                created_by=parent.created_by,
                last_updated_by=parent.last_updated_by,
                created_at_ms=int(parent.created_at_ms),
                last_updated_at_ms=int(parent.last_updated_at_ms),
            )
        )

    def delete_skill_tag(
        self,
        name: str,
        key: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        validated_key = _validate_skill_tag(key, "").key  # type: ignore[no-untyped-call]
        parent = self._get_skill_entity_optional(name, organization)
        if parent is None:
            raise MlflowException(
                f"Tag '{validated_key}' not found on Skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        tags_map = _unpack_str_dict(parent.packed_tags)
        if validated_key not in tags_map:
            raise MlflowException(
                f"Tag '{validated_key}' not found on Skill '{name}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        del tags_map[validated_key]
        self._save_skill_entity(
            SkillEntity(
                scope=_SCOPE,
                organization=parent.organization,
                name=parent.name,
                description=parent.description,
                packed_icons=parent.packed_icons,
                packed_tags=_pack_json(tags_map),
                packed_aliases=parent.packed_aliases,
                created_by=parent.created_by,
                last_updated_by=parent.last_updated_by,
                created_at_ms=int(parent.created_at_ms),
                last_updated_at_ms=int(parent.last_updated_at_ms),
            )
        )

    def set_skill_version_tag(
        self,
        name: str,
        version: int,
        key: str,
        value: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)  # type: ignore[no-untyped-call]
        tag = _validate_skill_tag(key, value)  # type: ignore[no-untyped-call]
        existing = self._fetch_skill_version_entity(name, version, organization)
        tags_map = _unpack_str_dict(existing.packed_tags)
        tags_map[tag.key] = tag.value
        self._save_skill_version_entity(
            SkillVersionEntity(
                scope=_SCOPE,
                organization=existing.organization,
                name=existing.name,
                skill_version=int(existing.skill_version),
                source_type=existing.source_type,
                source_uri=existing.source_uri,
                git_ref=existing.git_ref,
                subpath=existing.subpath,
                digest=existing.digest,
                status=existing.status,
                packed_tags=_pack_json(tags_map),
                created_by=existing.created_by,
                last_updated_by=existing.last_updated_by,
                created_at_ms=int(existing.created_at_ms),
                last_updated_at_ms=int(existing.last_updated_at_ms),
            )
        )

    def delete_skill_version_tag(
        self,
        name: str,
        version: int,
        key: str,
        organization: str = "",
    ) -> None:
        self._validate_skill_identity(name, organization)
        _validate_skill_version(version)  # type: ignore[no-untyped-call]
        validated_key = _validate_skill_tag(key, "").key  # type: ignore[no-untyped-call]
        existing = self._get_skill_version_entity_optional(name, version, organization)
        if existing is None or existing.status == SkillStatus.DELETED.value:
            raise MlflowException(
                f"Tag '{validated_key}' not found on Skill version '{name}' version '{version}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        tags_map = _unpack_str_dict(existing.packed_tags)
        if validated_key not in tags_map:
            raise MlflowException(
                f"Tag '{validated_key}' not found on Skill version '{name}' version '{version}'",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        del tags_map[validated_key]
        self._save_skill_version_entity(
            SkillVersionEntity(
                scope=_SCOPE,
                organization=existing.organization,
                name=existing.name,
                skill_version=int(existing.skill_version),
                source_type=existing.source_type,
                source_uri=existing.source_uri,
                git_ref=existing.git_ref,
                subpath=existing.subpath,
                digest=existing.digest,
                status=existing.status,
                packed_tags=_pack_json(tags_map),
                created_by=existing.created_by,
                last_updated_by=existing.last_updated_by,
                created_at_ms=int(existing.created_at_ms),
                last_updated_at_ms=int(existing.last_updated_at_ms),
            )
        )
