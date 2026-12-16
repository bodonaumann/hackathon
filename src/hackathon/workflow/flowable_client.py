"""Async Flowable 7.x REST API client for the BPMN 2.0 control plane."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import httpx

PROCESS_ID: str = "portfolioMonitor"
DEFAULT_BPMN_PATH: Path = (
    Path(__file__).resolve().parents[3] / "workflows" / "portfolio_monitor.bpmn20.xml"
)
DEFAULT_DEPLOYMENT_NAME: str = "hackathon-portfolio-monitor"
CLEARING_PROCESS_ID: str = "clearingExceptionReview"
CLEARING_BPMN_PATH: Path = (
    Path(__file__).resolve().parents[3] / "workflows" / "clearing_exception.bpmn20.xml"
)
CLEARING_DEPLOYMENT_NAME: str = "hackathon-clearing-exception"
# Operational HTTP timeout (seconds) documented in SPEC.md [BPMN-1].
# ponytail: Synchronous HTTP service tasks cap single-run duration at ~10-30s;
# upgrade to Flowable external-worker tasks for long-running ML jobs without schema changes.
DEFAULT_TIMEOUT_S: float = 15.0

_INT32_MIN = -(2**31)
_INT32_MAX = (2**31) - 1


class FlowableError(RuntimeError):
    """Typed error raised when Flowable REST calls fail without leaking secrets."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _encode_flowable_variable(name: str, value: Any) -> dict[str, Any]:
    """Encode a Python value into a typed Flowable REST process variable entry."""
    if isinstance(value, bool):
        return {"name": name, "type": "boolean", "value": value}
    if isinstance(value, int):
        vtype = "integer" if _INT32_MIN <= value <= _INT32_MAX else "long"
        return {"name": name, "type": vtype, "value": value}
    if isinstance(value, float):
        return {"name": name, "type": "double", "value": value}
    if isinstance(value, str):
        return {"name": name, "type": "string", "value": value}
    if value is None:
        return {"name": name, "value": None}
    return {"name": name, "type": "json", "value": value}


class FlowableClient:
    """Async httpx wrapper for flowable/flowable-rest 7.x control-plane operations."""

    def __init__(
        self,
        base_url: str,
        *,
        username: str = "rest-admin",
        password: str = "test",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty URL string")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(
                base_url=self._base_url,
                auth=httpx.BasicAuth(username, password),
                timeout=httpx.Timeout(timeout_s),
                transport=transport,
            )
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = await self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise FlowableError(f"Flowable {method} {path} timed out") from exc
        except httpx.HTTPError as exc:
            raise FlowableError(
                f"Flowable {method} {path} transport error: {type(exc).__name__}"
            ) from exc

        if not (200 <= resp.status_code < 300):
            raise FlowableError(
                f"Flowable {method} {path} failed with HTTP {resp.status_code}",
                status_code=resp.status_code,
            )
        return resp

    async def health(self) -> bool:
        """Return True if Flowable REST engine endpoint responds HTTP 200."""
        for path in ("/service/management/engine", "/actuator/health"):
            try:
                resp = await self._client.get(path)
            except httpx.HTTPError:
                return False
            if resp.status_code == 200:
                return True
            if resp.status_code != 404:
                return False
        return False

    async def deploy_process(
        self,
        bpmn_path: Path | str = DEFAULT_BPMN_PATH,
        *,
        deployment_name: str = DEFAULT_DEPLOYMENT_NAME,
    ) -> dict[str, Any]:
        """Idempotently deploy a BPMN 2.0 XML definition via Flowable REST."""
        path = Path(bpmn_path)
        if not path.is_file():
            raise FileNotFoundError(f"BPMN file not found: {path}")
        if not deployment_name.strip():
            raise ValueError("deployment_name must be a non-empty string")

        content = path.read_bytes()
        resp = await self._request(
            "POST",
            "/service/repository/deployments",
            data={
                "deploymentName": deployment_name,
                "enableDuplicateFiltering": "true",
            },
            files={"file": (path.name, content, "application/xml")},
        )
        data = resp.json()
        if not isinstance(data, dict):
            raise FlowableError("Flowable deployment response was not a JSON object")
        return data

    async def start_process(
        self,
        process_key: str = PROCESS_ID,
        *,
        variables: Mapping[str, Any] | None = None,
        api_base_url: str = "",
        internal_token: str = "",
        trigger: str = "manual",
        scenario: str = "baseline",
    ) -> str:
        """Start a Flowable process instance and return its processInstanceId."""
        if not process_key.strip():
            raise ValueError("process_key must be a non-empty string")

        merged: dict[str, Any] = {}
        if process_key == PROCESS_ID:
            merged.update(
                {
                    "apiBaseUrl": api_base_url.rstrip("/"),
                    "internalToken": internal_token,
                    "trigger": trigger,
                    "scenario": scenario,
                    "driftSpike": False,
                    "fraudSurge": False,
                    "newAlertCount": 0,
                }
            )
        else:
            merged.update({"trigger": trigger, "scenario": scenario})
        if variables:
            merged.update(variables)

        payload = {
            "processDefinitionKey": process_key,
            "variables": [_encode_flowable_variable(k, v) for k, v in merged.items()],
        }
        resp = await self._request("POST", "/service/runtime/process-instances", json=payload)
        data = resp.json()
        run_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(run_id, str) or not run_id.strip():
            raise FlowableError("Flowable start_process response missing valid processInstanceId")
        return run_id

    async def get_process_trace(
        self, process_instance_id: str, *, size: int = 100
    ) -> list[dict[str, Any]]:
        """Query ordered historic activity instances for a completed or active run."""
        if not isinstance(process_instance_id, str) or not process_instance_id.strip():
            raise ValueError("process_instance_id must be a non-empty string")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")

        resp = await self._request(
            "GET",
            "/service/history/historic-activity-instances",
            params={
                "processInstanceId": process_instance_id,
                "sort": "startTime",
                "order": "asc",
                "size": str(size),
            },
        )
        body = resp.json()
        raw_items = body.get("data", []) if isinstance(body, dict) else []
        if not isinstance(raw_items, list):
            raise FlowableError("Flowable historic-activity-instances response missing data list")

        return [
            {
                "activity_id": str(item.get("activityId", "")),
                "activity_name": str(item.get("activityName") or item.get("activityId", "")),
                "activity_type": str(item.get("activityType", "")),
                "start_time": item.get("startTime"),
                "end_time": item.get("endTime"),
                "duration_ms": item.get("durationInMillis"),
                "execution_id": str(item.get("executionId", "")),
            }
            for item in raw_items
            if isinstance(item, Mapping)
        ]

    async def list_tasks(
        self,
        *,
        assignee: str | None = None,
        candidate_group: str | None = None,
        unassigned: bool = False,
        size: int = 50,
    ) -> list[dict[str, Any]]:
        """List active Flowable human userTasks with their process variables."""
        params: dict[str, str] = {
            "sort": "createTime",
            "order": "desc",
            "size": str(max(1, min(size, 200))),
            "includeProcessVariables": "true",
        }
        if assignee:
            params["assignee"] = assignee
        if candidate_group:
            params["candidateGroup"] = candidate_group
        if unassigned:
            params["unassigned"] = "true"
        resp = await self._request("GET", "/service/runtime/tasks", params=params)
        body = resp.json()
        raw_items = body.get("data", []) if isinstance(body, dict) else []
        tasks: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            raw_vars = item.get("variables", [])
            vars_map: dict[str, Any] = {}
            if isinstance(raw_vars, list):
                for v in raw_vars:
                    if isinstance(v, Mapping) and v.get("name"):
                        vname = str(v["name"])
                        if (
                            "token" in vname.lower()
                            or "password" in vname.lower()
                            or vname in {"apiBaseUrl", "internalToken"}
                        ):
                            continue
                        vars_map[vname] = v.get("value")
            tasks.append(
                {
                    "id": str(item.get("id", "")),
                    "name": str(item.get("name") or item.get("taskDefinitionKey") or "Task"),
                    "task_definition_key": str(item.get("taskDefinitionKey", "")),
                    "description": str(item.get("description") or ""),
                    "assignee": item.get("assignee"),
                    "create_time": item.get("createTime"),
                    "process_instance_id": str(item.get("processInstanceId", "")),
                    "process_definition_id": str(item.get("processDefinitionId", "")),
                    "variables": vars_map,
                }
            )
        return tasks

    async def claim_task(self, task_id: str, user_id: str) -> None:
        """Claim a Flowable userTask for ``user_id``."""
        if not task_id.strip() or not user_id.strip():
            raise ValueError("task_id and user_id must be non-empty")
        await self._request(
            "POST",
            f"/service/runtime/tasks/{task_id}",
            json={"action": "claim", "assignee": user_id},
        )

    async def unclaim_task(self, task_id: str) -> None:
        """Release a claimed Flowable userTask back to candidate pool."""
        if not task_id.strip():
            raise ValueError("task_id must be non-empty")
        await self._request(
            "POST",
            f"/service/runtime/tasks/{task_id}",
            json={"action": "claim", "assignee": None},
        )

    async def complete_task(
        self, task_id: str, *, variables: Mapping[str, Any] | None = None
    ) -> None:
        """Complete a Flowable userTask with optional form/resolution variables."""
        if not task_id.strip():
            raise ValueError("task_id must be non-empty")
        payload: dict[str, Any] = {"action": "complete"}
        if variables:
            payload["variables"] = [_encode_flowable_variable(k, v) for k, v in variables.items()]
        await self._request("POST", f"/service/runtime/tasks/{task_id}", json=payload)

    async def list_process_instances(self, *, size: int = 50) -> list[dict[str, Any]]:
        """List active and recent historic Flowable process instances (fallback when Inspector BFF unset)."""
        capped = str(max(1, min(size, 100)))
        resp = await self._request(
            "GET",
            "/service/history/historic-process-instances",
            params={
                "sort": "startTime",
                "order": "desc",
                "size": capped,
                "includeProcessVariables": "true",
            },
        )
        body = resp.json()
        raw_items = body.get("data", []) if isinstance(body, dict) else []
        out: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            vars_map: dict[str, Any] = {}
            for v in item.get("variables", []) or []:
                if isinstance(v, Mapping) and v.get("name"):
                    vn = str(v["name"])
                    if "token" in vn.lower() or "password" in vn.lower():
                        continue
                    vars_map[vn] = v.get("value")
            ended = item.get("endTime") is not None
            out.append(
                {
                    "id": str(item.get("id", "")),
                    "engine_id": "hackathon-flowable",
                    "process_definition_key": str(
                        item.get("processDefinitionKey")
                        or str(item.get("processDefinitionId", "")).split(":")[0]
                    ),
                    "process_definition_name": str(
                        item.get("processDefinitionName") or item.get("processDefinitionKey") or ""
                    ),
                    "status": "COMPLETED" if ended else "ACTIVE",
                    "start_time": item.get("startTime"),
                    "end_time": item.get("endTime"),
                    "duration_ms": item.get("durationInMillis"),
                    "variables": vars_map,
                }
            )
        return out
