"""Tests for Flowable 7.x BPMN 2.0 control plane, REST client, and task handlers."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from hackathon.live_contracts import (
    ALLOWED_ALERT_TYPES,
    ALLOWED_FRAUD_SIGNATURES,
    AlertCaseEvent,
    BpmnStateEvent,
)
from hackathon.workflow import (
    ALERT_ACTION_MAP,
    DEFAULT_BPMN_PATH,
    DEFAULT_DEPLOYMENT_NAME,
    GATEWAY_ID,
    PROCESS_ID,
    BpmnCallbackDelegate,
    BpmnTaskHandlers,
    FlowableClient,
    FlowableError,
    map_alert_action,
    triage_alert_cases,
)
from hackathon.workflow.handlers import map_fraud_signature_action

REPO_ROOT = Path(__file__).resolve().parents[1]
BPMN_NS = "http://www.omg.org/spec/BPMN/20100524/MODEL"
FLOWABLE_NS = "http://flowable.org/bpmn"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
NS = {"bpmn": BPMN_NS, "flowable": FLOWABLE_NS, "xsi": XSI_NS}


def _bpmn_field_map(service_task: ET.Element) -> dict[str, str]:
    """Extract flowable:field name -> string/expression text from a BPMN serviceTask."""
    fields: dict[str, str] = {}
    ext = service_task.find("bpmn:extensionElements", NS)
    if ext is None:
        return fields
    for field_el in ext.findall("flowable:field", NS):
        name = field_el.attrib.get("name", "")
        str_el = field_el.find("flowable:string", NS)
        expr_el = field_el.find("flowable:expression", NS)
        if str_el is not None and str_el.text is not None:
            fields[name] = str_el.text.strip()
        elif expr_el is not None and expr_el.text is not None:
            fields[name] = expr_el.text.strip()
        else:
            fields[name] = field_el.attrib.get("stringValue") or field_el.attrib.get("expression", "")
    return fields


# ---------------------------------------------------------------------------
# 1. Dependency hygiene (pyproject.toml)
# ---------------------------------------------------------------------------


def test_pyproject_removed_spiffworkflow_and_moved_httpx_to_runtime() -> None:
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    data = tomllib.loads(raw)

    runtime_deps: list[str] = data["project"]["dependencies"]
    dev_deps: list[str] = data.get("dependency-groups", {}).get("dev", [])

    assert all("spiffworkflow" not in dep.lower() for dep in runtime_deps)
    assert all("spiffworkflow" not in dep.lower() for dep in dev_deps)
    assert any(dep.lower().startswith("httpx") for dep in runtime_deps)
    assert all(not dep.lower().startswith("httpx") for dep in dev_deps)


# ---------------------------------------------------------------------------
# 2. Flowable 7.x BPMN 2.0 XML structural validation
# ---------------------------------------------------------------------------


def test_bpmn_xml_structure_tasks_headers_and_gateway_juel() -> None:
    assert DEFAULT_BPMN_PATH.is_file(), f"Missing BPMN file at {DEFAULT_BPMN_PATH}"
    xml_text = DEFAULT_BPMN_PATH.read_text(encoding="utf-8")
    assert "ponytail:" in xml_text
    assert "external-worker" in xml_text

    root = ET.fromstring(xml_text)
    assert root.tag == f"{{{BPMN_NS}}}definitions"

    process = root.find("bpmn:process", NS)
    assert process is not None, "Missing executable <process> element"
    assert process.attrib["id"] == PROCESS_ID == "portfolioMonitor"
    assert process.attrib.get("isExecutable") == "true"

    # Start & End events
    start_ids = [el.attrib["id"] for el in process.findall("bpmn:startEvent", NS)]
    end_ids = [el.attrib["id"] for el in process.findall("bpmn:endEvent", NS)]
    assert start_ids == ["startMonitor"]
    assert set(end_ids) == {"endNormal", "endAlert"}

    # Canonical 10 node IDs preserved for Live Monitor BPMN SVG compatibility
    canonical_node_ids = {
        "startMonitor",
        "gather_window",
        "validate_and_drift",
        "reclassify_portfolio",
        "alert_or_drift_gate",
        "publish_snapshot",
        "triage_alerts",
        "review_triaged_alerts",
        "endNormal",
        "endAlert",
    }
    actual_node_ids = {
        el.attrib["id"]
        for tag in (
            "bpmn:startEvent",
            "bpmn:serviceTask",
            "bpmn:userTask",
            "bpmn:exclusiveGateway",
            "bpmn:endEvent",
        )
        for el in process.findall(tag, NS)
    }
    assert actual_node_ids == canonical_node_ids

    # Exact 5 built-in Flowable HTTP service tasks (zero custom Java classes)
    expected_endpoints = {
        "gather_window": "${apiBaseUrl}/internal/bpmn/gather",
        "validate_and_drift": "${apiBaseUrl}/internal/bpmn/validate_drift",
        "reclassify_portfolio": "${apiBaseUrl}/internal/bpmn/reclassify",
        "publish_snapshot": "${apiBaseUrl}/internal/bpmn/publish_snapshot",
        "triage_alerts": "${apiBaseUrl}/internal/bpmn/triage_alerts",
    }
    service_tasks = {el.attrib["id"]: el for el in process.findall("bpmn:serviceTask", NS)}
    assert set(service_tasks.keys()) == set(expected_endpoints.keys())

    for task_id, endpoint_url in expected_endpoints.items():
        task_el = service_tasks[task_id]
        assert task_el.attrib.get(f"{{{FLOWABLE_NS}}}type") == "http", task_id
        assert f"{{{FLOWABLE_NS}}}class" not in task_el.attrib, task_id
        assert f"{{{FLOWABLE_NS}}}delegateExpression" not in task_el.attrib, task_id

        fields = _bpmn_field_map(task_el)
        assert fields.get("requestMethod") == "POST", task_id
        assert fields.get("requestUrl") == endpoint_url, task_id
        headers = fields.get("requestHeaders", "")
        assert "Content-Type: application/json" in headers, task_id
        assert "X-Internal-Bpmn-Token: ${internalToken}" in headers, task_id
        body = fields.get("requestBody", "")
        assert "${execution.processInstanceId}" in body, task_id
        assert "${scenario}" in body, task_id
        assert "${trigger}" in body, task_id
        assert fields.get("saveResponseVariableAsJson") == "true", task_id
        assert fields.get("responseVariableName"), f"{task_id} must set responseVariableName"

    # Execution listeners project JSON response fields into top-level JUEL gateway variables
    validate_listeners = service_tasks["validate_and_drift"].findall(
        "bpmn:extensionElements/flowable:executionListener", NS
    )
    assert any(
        el.attrib.get("event") == "end" and "driftSpike" in el.attrib.get("expression", "")
        for el in validate_listeners
    )
    assert any(
        el.attrib.get("event") == "end"
        and el.attrib.get("expression")
        == "${execution.setVariable('fraudSurge', validateDriftResult.path('fraudSurge').asBoolean(false))}"
        for el in validate_listeners
    )
    reclassify_listeners = service_tasks["reclassify_portfolio"].findall(
        "bpmn:extensionElements/flowable:executionListener", NS
    )
    assert any(
        el.attrib.get("event") == "end" and "newAlertCount" in el.attrib.get("expression", "")
        for el in reclassify_listeners
    )

    # Exclusive gateway with default normal flow and exact Flowable JUEL alert condition
    gateways = {el.attrib["id"]: el for el in process.findall("bpmn:exclusiveGateway", NS)}
    assert GATEWAY_ID in gateways
    gw = gateways[GATEWAY_ID]
    assert gw.attrib.get("default") == "flow_normal"

    flows = {el.attrib["id"]: el for el in process.findall("bpmn:sequenceFlow", NS)}
    edges = {(el.attrib["sourceRef"], el.attrib["targetRef"]) for el in flows.values()}
    assert ("startMonitor", "gather_window") in edges
    assert ("gather_window", "validate_and_drift") in edges
    assert ("validate_and_drift", "reclassify_portfolio") in edges
    assert ("reclassify_portfolio", "alert_or_drift_gate") in edges
    assert ("alert_or_drift_gate", "publish_snapshot") in edges
    assert ("alert_or_drift_gate", "triage_alerts") in edges
    assert ("publish_snapshot", "endNormal") in edges
    assert ("triage_alerts", "review_triaged_alerts") in edges
    assert ("review_triaged_alerts", "endAlert") in edges

    normal_flow = flows["flow_normal"]
    assert normal_flow.attrib["sourceRef"] == "alert_or_drift_gate"
    assert normal_flow.attrib["targetRef"] == "publish_snapshot"
    assert normal_flow.find("bpmn:conditionExpression", NS) is None

    alert_flow = flows["flow_alert"]
    assert alert_flow.attrib["sourceRef"] == "alert_or_drift_gate"
    assert alert_flow.attrib["targetRef"] == "triage_alerts"
    cond = alert_flow.find("bpmn:conditionExpression", NS)
    assert cond is not None
    assert cond.attrib.get(f"{{{XSI_NS}}}type") == "tFormalExpression"
    assert (cond.text or "").strip() == (
        "${driftSpike == true || newAlertCount > 0 || fraudSurge == true}"
    )


# ---------------------------------------------------------------------------
# 3. FlowableClient unit tests (httpx.MockTransport)
# ---------------------------------------------------------------------------


def test_flowable_client_health_deploy_start_and_trace() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": dict(request.url.params),
                "auth": request.headers.get("authorization", ""),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content,
            }
        )
        if (
            request.method == "GET"
            and request.url.path == "/flowable-rest/service/management/engine"
        ):
            return httpx.Response(200, json={"name": "default", "version": "7.1.0"})
        if (
            request.method == "POST"
            and request.url.path == "/flowable-rest/service/repository/deployments"
        ):
            return httpx.Response(
                201,
                json={
                    "id": "dep-001",
                    "name": DEFAULT_DEPLOYMENT_NAME,
                    "deploymentTime": "2026-12-14T16:30:00Z",
                },
            )
        if (
            request.method == "POST"
            and request.url.path == "/flowable-rest/service/runtime/process-instances"
        ):
            return httpx.Response(
                201,
                json={"id": "proc-inst-42", "processDefinitionKey": PROCESS_ID, "ended": True},
            )
        if (
            request.method == "GET"
            and request.url.path == "/flowable-rest/service/history/historic-activity-instances"
        ):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "activityId": "startMonitor",
                            "activityName": "Start Portfolio Monitor",
                            "activityType": "startEvent",
                            "startTime": "2026-12-14T16:30:01.000Z",
                            "endTime": "2026-12-14T16:30:01.001Z",
                            "durationInMillis": 1,
                            "executionId": "exec-1",
                        },
                        {
                            "activityId": "gather_window",
                            "activityName": "Gather Rolling Window",
                            "activityType": "serviceTask",
                            "startTime": "2026-12-14T16:30:01.002Z",
                            "endTime": "2026-12-14T16:30:01.020Z",
                            "durationInMillis": 18,
                            "executionId": "exec-1",
                        },
                    ]
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with FlowableClient(
            "http://flowable:8080/flowable-rest",
            username="rest-admin",
            password="super-secret-password",
            transport=transport,
        ) as client:
            assert await client.health() is True

            dep = await client.deploy_process(DEFAULT_BPMN_PATH)
            assert dep["id"] == "dep-001"
            assert dep["name"] == DEFAULT_DEPLOYMENT_NAME

            run_id = await client.start_process(
                api_base_url="http://api:8000/",
                internal_token="tok-internal-999",
                trigger="jsd_spike",
                scenario="abrupt-drift",
                variables={"customFlag": True},
            )
            assert run_id == "proc-inst-42"

            trace = await client.get_process_trace(run_id)
            assert len(trace) == 2
            assert trace[0]["activity_id"] == "startMonitor"
            assert trace[1]["activity_id"] == "gather_window"
            assert trace[1]["duration_ms"] == 18

    asyncio.run(_run())

    expected_auth = "Basic " + base64.b64encode(b"rest-admin:super-secret-password").decode("ascii")
    assert len(seen) == 4
    assert all(req["auth"] == expected_auth for req in seen)

    # Verify multipart deployment idempotency flag
    dep_req = seen[1]
    assert "multipart/form-data" in dep_req["content_type"]
    dep_body = dep_req["body"].decode("utf-8", errors="replace")
    assert 'name="enableDuplicateFiltering"' in dep_body
    assert "true" in dep_body
    assert DEFAULT_DEPLOYMENT_NAME in dep_body
    assert "portfolio_monitor.bpmn20.xml" in dep_body

    # Verify start_process payload & typed Flowable variables
    start_payload = json.loads(seen[2]["body"].decode("utf-8"))
    assert start_payload["processDefinitionKey"] == PROCESS_ID
    vars_by_name = {v["name"]: v for v in start_payload["variables"]}
    assert vars_by_name["apiBaseUrl"] == {
        "name": "apiBaseUrl",
        "type": "string",
        "value": "http://api:8000",
    }
    assert vars_by_name["internalToken"]["value"] == "tok-internal-999"
    assert vars_by_name["trigger"]["value"] == "jsd_spike"
    assert vars_by_name["scenario"]["value"] == "abrupt-drift"
    assert vars_by_name["driftSpike"] == {"name": "driftSpike", "type": "boolean", "value": False}
    assert vars_by_name["fraudSurge"] == {"name": "fraudSurge", "type": "boolean", "value": False}
    assert vars_by_name["newAlertCount"] == {
        "name": "newAlertCount",
        "type": "integer",
        "value": 0,
    }
    assert vars_by_name["customFlag"] == {"name": "customFlag", "type": "boolean", "value": True}

    # Verify trace query params (explicit size>=100 avoids Flowable's default 10-row page cap)
    assert seen[3]["query"] == {
        "processInstanceId": "proc-inst-42",
        "sort": "startTime",
        "order": "asc",
        "size": "100",
    }


def test_flowable_client_error_timeout_and_no_secret_leakage() -> None:
    secret_pw = "ultra-secret-pw-123"
    secret_tok = "ultra-secret-bpmn-token-456"

    def fail_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server failure")

    def raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async def _run() -> None:
        async with FlowableClient(
            "http://flowable:8080/flowable-rest",
            password=secret_pw,
            transport=httpx.MockTransport(fail_500),
        ) as client:
            assert await client.health() is False
            with pytest.raises(FlowableError) as exc_info:
                await client.start_process(
                    api_base_url="http://api:8000", internal_token=secret_tok
                )
            assert exc_info.value.status_code == 500
            assert secret_pw not in str(exc_info.value)
            assert secret_tok not in str(exc_info.value)

        async with FlowableClient(
            "http://flowable:8080/flowable-rest",
            password=secret_pw,
            transport=httpx.MockTransport(raise_timeout),
        ) as client:
            assert await client.health() is False
            with pytest.raises(FlowableError) as timeout_exc:
                await client.deploy_process(DEFAULT_BPMN_PATH)
            assert timeout_exc.value.status_code is None
            assert secret_pw not in str(timeout_exc.value)

    asyncio.run(_run())


def test_flowable_client_start_process_fraud_surge_override() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(201, json={"id": "proc-inst-fraud-1"})

    async def _run() -> str:
        async with FlowableClient(
            "http://flowable:8080/flowable-rest",
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.start_process(
                api_base_url="http://api:8000",
                internal_token="tok",
                trigger="fraud_surge",
                scenario="fraud-wave",
                variables={"fraudSurge": True},
            )

    assert asyncio.run(_run()) == "proc-inst-fraud-1"
    vars_by_name = {v["name"]: v for v in captured[0]["variables"]}
    assert vars_by_name["fraudSurge"] == {"name": "fraudSurge", "type": "boolean", "value": True}


def test_flowable_client_input_validation() -> None:
    with pytest.raises(ValueError):
        FlowableClient("")

    async def _run() -> None:
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
        async with FlowableClient("http://flowable:8080", transport=transport) as client:
            with pytest.raises(ValueError):
                await client.get_process_trace("   ")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Pure Python BPMN Task Handlers & Banking Action Mapping
# ---------------------------------------------------------------------------


def test_alert_action_map_exact_banking_actions_and_unknown_rejection() -> None:
    expected = {
        "HIDDEN_RISK": "Credit Limit & Direct-Debit Review",
        "REVOLVER": "Credit Limit & Direct-Debit Review",
        "EMERGING_STRESS": "Early-Warning Outreach",
        "SILENT_ATTRITION": "Retention Offer",
        "DRIFT_SPIKE": "Portfolio Risk Committee Escalation",
        "FRAUD_SIGNATURE": "Real-Time Hold & Fraud Analyst Queue",
        "FRAUD_SURGE": "SOC Fraud Wave Escalation & Rule Tightening",
    }
    assert set(ALERT_ACTION_MAP.keys()) == set(ALLOWED_ALERT_TYPES)
    assert ALERT_ACTION_MAP == expected
    for alert_type, action in expected.items():
        assert map_alert_action(alert_type) == action

    with pytest.raises(ValueError):
        map_alert_action("UNKNOWN_ALERT")


def test_map_fraud_signature_action_all_seven_signatures_and_surge() -> None:
    expected = {
        "CARD_TESTING_LADDER": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "IMPOSSIBLE_TRAVEL": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "DORMANT_ATO": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "SPLIT_TICKET_STRUCTURING": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "VELOCITY_BURST": "Real-Time Hold & Fraud Analyst Queue",
        "PEER_CHANNEL_BREAK": "Real-Time Hold & Fraud Analyst Queue",
        "BIN_MERCHANT_WAVE": "SOC Fraud Wave Escalation & Rule Tightening",
        "FRAUD_SURGE": "SOC Fraud Wave Escalation & Rule Tightening",
    }
    assert set(ALLOWED_FRAUD_SIGNATURES).issubset(expected.keys())
    for sig, action in expected.items():
        assert map_fraud_signature_action(sig) == action

    with pytest.raises(ValueError):
        map_fraud_signature_action("UNKNOWN_SIGNATURE")


def test_triage_alert_cases_resolves_fraud_signatures_and_preserves_risk_actions() -> None:
    raw_alerts: list[AlertCaseEvent | dict[str, Any]] = [
        # All 7 signatures via drivers / metadata
        {
            "case_id": "fraud-1",
            "account_id": "ACC-1001",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "CRITICAL",
            "drivers": ["CARD_TESTING_LADDER(3 small probes -> 1200 CHF)"],
        },
        AlertCaseEvent(
            case_id="fraud-2",
            ts_ms=1_780_000_000_100,
            account_id="ACC-1002",
            alert_type="FRAUD_SIGNATURE",
            severity="CRITICAL",
            recommended_action="placeholder",
            drivers=["signature=IMPOSSIBLE_TRAVEL", "distance_km=950"],
        ),
        {
            "case_id": "fraud-3",
            "account_id": "ACC-1003",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "HIGH",
            "metadata": {"fraud_signature": "DORMANT_ATO"},
            "drivers": ["dormant_days=120"],
        },
        {
            "case_id": "fraud-4",
            "account_id": "ACC-1004",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "HIGH",
            "signature": "SPLIT_TICKET_STRUCTURING",
            "drivers": ["split_count=4"],
        },
        AlertCaseEvent(
            case_id="fraud-5",
            ts_ms=1_780_000_000_200,
            account_id="ACC-1005",
            alert_type="FRAUD_SIGNATURE",
            severity="HIGH",
            recommended_action="placeholder",
            drivers=["VELOCITY_BURST: 8 txns / 60s"],
        ),
        {
            "case_id": "fraud-6",
            "account_id": "ACC-1006",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "MEDIUM",
            "drivers": ["PEER_CHANNEL_BREAK"],
        },
        {
            "case_id": "fraud-7",
            "account_id": "ACC-1007",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "CRITICAL",
            "drivers": ["BIN_MERCHANT_WAVE(merchant=M-99)"],
        },
        # Multi-signature alert escalates to highest-severity action
        {
            "case_id": "fraud-multi",
            "account_id": "ACC-1008",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "CRITICAL",
            "drivers": ["VELOCITY_BURST(5/min)", "CARD_TESTING_LADDER(probe)"],
        },
        # Portfolio FRAUD_SURGE keeps SOC action even if lower signature mentioned in driver
        {
            "case_id": "fraud-surge",
            "account_id": "PORTFOLIO",
            "alert_type": "FRAUD_SURGE",
            "severity": "CRITICAL",
            "drivers": ["ewma=0.14>ucl_crit=0.06", "dominant=VELOCITY_BURST"],
        },
        # Generic FRAUD_SIGNATURE without explicit signature falls back to ALERT_ACTION_MAP
        {
            "case_id": "fraud-generic",
            "account_id": "ACC-1009",
            "alert_type": "FRAUD_SIGNATURE",
            "severity": "HIGH",
            "drivers": ["anomaly_score=0.91"],
        },
        # Existing risk alert untouched even if driver mentions a fraud term
        {
            "case_id": "risk-1",
            "account_id": "ACC-1010",
            "alert_type": "HIDDEN_RISK",
            "severity": "HIGH",
            "drivers": ["pay_ratio(-2.1σ)"],
        },
    ]

    triaged = triage_alert_cases(raw_alerts, now_ms=1_780_000_000_500)
    actions_by_id = {a.case_id: a.recommended_action for a in triaged}
    assert actions_by_id == {
        "fraud-1": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "fraud-2": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "fraud-3": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "fraud-4": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "fraud-5": "Real-Time Hold & Fraud Analyst Queue",
        "fraud-6": "Real-Time Hold & Fraud Analyst Queue",
        "fraud-7": "SOC Fraud Wave Escalation & Rule Tightening",
        "fraud-multi": "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
        "fraud-surge": "SOC Fraud Wave Escalation & Rule Tightening",
        "fraud-generic": "Real-Time Hold & Fraud Analyst Queue",
        "risk-1": "Credit Limit & Direct-Debit Review",
    }


def test_triage_alert_cases_enforces_deterministic_banking_actions() -> None:
    raw_alerts = [
        {
            "case_id": "case-1",
            "account_id": "ACC-0001",
            "alert_type": "HIDDEN_RISK",
            "severity": "HIGH",
            "drivers": ["pay_ratio(-2.1σ)"],
        },
        AlertCaseEvent(
            case_id="case-2",
            ts_ms=1_780_000_000_000,
            account_id="ACC-0002",
            alert_type="SILENT_ATTRITION",
            severity="MEDIUM",
            recommended_action="placeholder",
            drivers=["spend_velocity(-1.8σ)"],
        ),
    ]
    triaged = triage_alert_cases(raw_alerts, now_ms=1_780_000_000_500)
    assert len(triaged) == 2
    assert all(isinstance(a, AlertCaseEvent) for a in triaged)
    assert triaged[0].recommended_action == "Credit Limit & Direct-Debit Review"
    assert triaged[0].ts_ms == 1_780_000_000_500
    assert triaged[1].recommended_action == "Retention Offer"
    assert triaged[1].ts_ms == 1_780_000_000_000


def test_task_handlers_normal_branch_and_ordered_bpmn_events() -> None:
    events: list[BpmnStateEvent] = []
    ts_counter = iter(range(1_780_000_001_000, 1_780_000_020_000, 100))

    delegate = BpmnCallbackDelegate(
        gather=lambda p: {"windowTxns": 250, "watermarkSeqId": 100},
        validate_drift=lambda p: {
            "driftSpike": False,
            "jsdValue": 0.014,
            "statementMathOkRate": 1.0,
        },
        reclassify=lambda p: {"newAlertCount": 0, "snapshotId": "snap-normal-1"},
        publish_snapshot=lambda p: {"published": True, "snapshotId": "snap-normal-1"},
        triage_alerts=lambda p: {"alerts": []},
    )
    handlers = BpmnTaskHandlers(delegate, on_event=events.append, clock_ms=lambda: next(ts_counter))
    payload = {
        "processInstanceId": "run-normal-1",
        "scenario": "baseline",
        "trigger": "timer",
        "internalToken": "must-not-leak-in-events",
    }

    r_gather = handlers.handle_gather(payload)
    r_drift = handlers.handle_validate_drift(payload)
    r_reclass = handlers.handle_reclassify(payload)
    assert r_gather["windowTxns"] == 250
    assert r_drift["driftSpike"] is False
    assert r_drift["fraudSurge"] is False
    assert r_drift["jsdValue"] == pytest.approx(0.014)
    assert r_drift["statementMathOkRate"] == pytest.approx(1.0)
    assert r_reclass["newAlertCount"] == 0
    assert r_reclass["snapshotId"] == "snap-normal-1"

    r_pub = handlers.handle_publish_snapshot(payload)
    assert r_pub["published"] is True

    observed = [(e.task_id, e.status, e.branch) for e in events]
    assert observed == [
        ("gather_window", "STARTED", ""),
        ("gather_window", "COMPLETED", ""),
        ("validate_and_drift", "STARTED", ""),
        ("validate_and_drift", "COMPLETED", ""),
        ("reclassify_portfolio", "STARTED", ""),
        ("reclassify_portfolio", "COMPLETED", ""),
        ("alert_or_drift_gate", "GATEWAY_TAKEN", "normal"),
        ("publish_snapshot", "STARTED", "normal"),
        ("publish_snapshot", "COMPLETED", "normal"),
    ]
    assert all(e.run_id == "run-normal-1" and e.process_id == PROCESS_ID for e in events)
    assert all("must-not-leak-in-events" not in json.dumps(e.to_dict()) for e in events)


def test_task_handlers_alert_branch_maps_all_five_banking_actions() -> None:
    events: list[BpmnStateEvent] = []
    delegate = BpmnCallbackDelegate(
        gather=lambda p: {"windowTxns": 400},
        validate_drift=lambda p: {
            "driftSpike": True,
            "jsdValue": 0.24,
            "statementMathOkRate": 1.0,
        },
        reclassify=lambda p: {"newAlertCount": len(ALLOWED_ALERT_TYPES), "snapshotId": "snap-alert-1"},
        publish_snapshot=lambda p: {"published": False},
        triage_alerts=lambda p: {
            "alerts": [
                {
                    "case_id": f"case-{idx}",
                    "account_id": f"ACC-{idx:04d}",
                    "alert_type": atype,
                    "severity": "HIGH",
                    "drivers": ["driver_a"],
                }
                for idx, atype in enumerate(ALLOWED_ALERT_TYPES, start=1)
            ]
        },
    )
    handlers = BpmnTaskHandlers(delegate, on_event=events.append, clock_ms=lambda: 1_780_000_100_000)
    payload = {
        "processInstanceId": "run-alert-1",
        "scenario": "recession-stress",
        "trigger": "jsd_spike",
    }

    handlers.handle_gather(payload)
    drift = handlers.handle_validate_drift(payload)
    reclass = handlers.handle_reclassify(payload)
    assert drift["driftSpike"] is True
    assert drift["fraudSurge"] is False
    assert reclass["newAlertCount"] == len(ALLOWED_ALERT_TYPES)

    triaged = handlers.handle_triage_alerts(payload)
    assert triaged["triagedCount"] == len(ALLOWED_ALERT_TYPES)
    actions_by_type = {a["alert_type"]: a["recommended_action"] for a in triaged["alerts"]}
    assert actions_by_type == ALERT_ACTION_MAP

    observed = [(e.task_id, e.status, e.branch) for e in events]
    assert observed[-3:] == [
        ("alert_or_drift_gate", "GATEWAY_TAKEN", "alert"),
        ("triage_alerts", "STARTED", "alert"),
        ("triage_alerts", "COMPLETED", "alert"),
    ]


def test_task_handlers_fraud_surge_branch_projects_boolean_and_triages() -> None:
    events: list[BpmnStateEvent] = []
    delegate = BpmnCallbackDelegate(
        gather=lambda p: {"windowTxns": 320},
        validate_drift=lambda p: {
            "drift_spike": False,
            "fraud_surge": True,
            "jsd_vs_baseline": 0.01,
            "statement_math_ok_rate": 1.0,
        },
        reclassify=lambda p: {"newAlertCount": 0, "snapshotId": "snap-fraud-1"},
        publish_snapshot=lambda p: {"published": False},
        triage_alerts=lambda p: {
            "alerts": [
                {
                    "case_id": "surge-case-1",
                    "account_id": "PORTFOLIO",
                    "alert_type": "FRAUD_SURGE",
                    "severity": "CRITICAL",
                    "drivers": ["ewma=0.18 > ucl_crit=0.05"],
                },
                {
                    "case_id": "sig-case-1",
                    "account_id": "ACC-9001",
                    "alert_type": "FRAUD_SIGNATURE",
                    "severity": "CRITICAL",
                    "drivers": ["CARD_TESTING_LADDER: 4 micro-auth probes"],
                },
            ]
        },
    )
    handlers = BpmnTaskHandlers(delegate, on_event=events.append, clock_ms=lambda: 1_780_000_150_000)
    payload = {
        "processInstanceId": "run-fraud-surge-1",
        "scenario": "fraud-wave",
        "trigger": "fraud_surge",
    }

    handlers.handle_gather(payload)
    drift = handlers.handle_validate_drift(payload)
    reclass = handlers.handle_reclassify(payload)
    assert drift["driftSpike"] is False
    assert drift["fraudSurge"] is True
    assert reclass["newAlertCount"] == 0

    # Gateway evaluates: driftSpike == true || newAlertCount > 0 || fraudSurge == true -> triage_alerts
    should_triage = (
        drift["driftSpike"] or reclass["newAlertCount"] > 0 or drift["fraudSurge"]
    )
    assert should_triage is True
    triaged = handlers.handle_triage_alerts(payload)
    assert triaged["triagedCount"] == 2
    assert triaged["actions"] == [
        "SOC Fraud Wave Escalation & Rule Tightening",
        "Temporary Card Freeze + 3DS Step-Up & SMS Verification",
    ]
    assert [(e.task_id, e.status, e.branch) for e in events[-3:]] == [
        ("alert_or_drift_gate", "GATEWAY_TAKEN", "alert"),
        ("triage_alerts", "STARTED", "alert"),
        ("triage_alerts", "COMPLETED", "alert"),
    ]


def test_task_handlers_emit_failed_event_on_exception() -> None:
    events: list[BpmnStateEvent] = []

    def boom(_payload: Mapping[str, Any]) -> Mapping[str, Any]:
        raise RuntimeError("drift detector crashed")

    delegate = BpmnCallbackDelegate(
        gather=lambda p: {"windowTxns": 10},
        validate_drift=boom,
        reclassify=lambda p: {},
        publish_snapshot=lambda p: {},
        triage_alerts=lambda p: {},
    )
    handlers = BpmnTaskHandlers(delegate, on_event=events.append, clock_ms=lambda: 1_780_000_200_000)

    with pytest.raises(RuntimeError, match="drift detector crashed"):
        handlers.handle_validate_drift({"processInstanceId": "run-fail-1", "scenario": "baseline"})

    assert [(e.task_id, e.status, e.branch) for e in events] == [
        ("validate_and_drift", "STARTED", ""),
        ("validate_and_drift", "FAILED", ""),
    ]
    assert events[-1].payload_summary["error_type"] == "RuntimeError"
    assert "drift detector crashed" in events[-1].payload_summary["error"]


# ---------------------------------------------------------------------------
# 5. Live Flowable 7.x integration test (gated on FLOWABLE_URL)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("FLOWABLE_URL"),
    reason="FLOWABLE_URL not set; skipping live Flowable 7.x integration test",
)
def test_live_flowable_deploy_and_execute_both_branches() -> None:
    flowable_url = os.environ["FLOWABLE_URL"]
    flowable_user = os.environ.get("FLOWABLE_USER", "rest-admin")
    flowable_pass = os.environ.get("FLOWABLE_PASS", "test")
    callback_host = os.environ.get("FLOWABLE_CALLBACK_HOST", "host.docker.internal")
    token = "live-integration-token-xyz"

    mode = {"drift": False, "alerts": 0, "fraud_surge": False}
    recorded_events: list[BpmnStateEvent] = []

    delegate = BpmnCallbackDelegate(
        gather=lambda p: {"windowTxns": 100},
        validate_drift=lambda p: {
            "driftSpike": mode["drift"],
            "fraudSurge": mode["fraud_surge"],
            "jsdValue": 0.25 if mode["drift"] else 0.01,
            "statementMathOkRate": 1.0,
        },
        reclassify=lambda p: {"newAlertCount": mode["alerts"], "snapshotId": "snap-live"},
        publish_snapshot=lambda p: {"published": True},
        triage_alerts=lambda p: {
            "alerts": [
                {
                    "case_id": "live-case-1",
                    "account_id": "PORTFOLIO" if mode["fraud_surge"] else "ACC-LIVE-1",
                    "alert_type": "FRAUD_SURGE" if mode["fraud_surge"] else "DRIFT_SPIKE",
                    "severity": "CRITICAL",
                    "drivers": ["ewma=0.18"] if mode["fraud_surge"] else ["jsd(+0.25)"],
                }
            ]
        },
    )
    handlers = BpmnTaskHandlers(delegate, on_event=recorded_events.append)
    route_map = {
        "/internal/bpmn/gather": handlers.handle_gather,
        "/internal/bpmn/validate_drift": handlers.handle_validate_drift,
        "/internal/bpmn/reclassify": handlers.handle_reclassify,
        "/internal/bpmn/publish_snapshot": handlers.handle_publish_snapshot,
        "/internal/bpmn/triage_alerts": handlers.handle_triage_alerts,
    }

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.headers.get("X-Internal-Bpmn-Token") != token:
                self.send_response(403)
                self.end_headers()
                return
            fn = route_map.get(self.path)
            if fn is None:
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            res = fn(body)
            out = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("0.0.0.0", 0), CallbackHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def _run() -> tuple[list[str], list[str], list[str]]:
        api_base = f"http://{callback_host}:{port}"
        async with FlowableClient(
            flowable_url, username=flowable_user, password=flowable_pass
        ) as client:
            assert await client.health() is True
            dep = await client.deploy_process(DEFAULT_BPMN_PATH)
            assert dep.get("id")

            # Normal branch
            mode["drift"] = False
            mode["alerts"] = 0
            mode["fraud_surge"] = False
            normal_run = await client.start_process(
                api_base_url=api_base,
                internal_token=token,
                trigger="timer",
                scenario="baseline",
            )
            normal_trace = [a["activity_id"] for a in await client.get_process_trace(normal_run)]

            # Alert branch (driftSpike + newAlertCount)
            mode["drift"] = True
            mode["alerts"] = 1
            mode["fraud_surge"] = False
            alert_run = await client.start_process(
                api_base_url=api_base,
                internal_token=token,
                trigger="jsd_spike",
                scenario="abrupt-drift",
            )
            alert_trace = [a["activity_id"] for a in await client.get_process_trace(alert_run)]

            # Fraud surge branch (driftSpike=False, newAlertCount=0, fraudSurge=True -> triage_alerts)
            mode["drift"] = False
            mode["alerts"] = 0
            mode["fraud_surge"] = True
            surge_run = await client.start_process(
                api_base_url=api_base,
                internal_token=token,
                trigger="fraud_surge",
                scenario="fraud-wave",
            )
            surge_trace = [a["activity_id"] for a in await client.get_process_trace(surge_run)]
            return normal_trace, alert_trace, surge_trace

    try:
        normal_ids, alert_ids, surge_ids = asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()

    assert "publish_snapshot" in normal_ids
    assert "triage_alerts" not in normal_ids
    assert "triage_alerts" in alert_ids
    assert "publish_snapshot" not in alert_ids
    assert "triage_alerts" in surge_ids
    assert "publish_snapshot" not in surge_ids


def test_bpmn_files_include_complete_bpmndi_coordinates() -> None:
    """Both Flowable BPMN models must contain BPMN-DI shapes & edges for Process Inspector (bpmn-js)."""
    bpmndi_ns = "http://www.omg.org/spec/BPMN/20100524/DI"
    dc_ns = "http://www.omg.org/spec/DD/20100524/DC"
    di_ns = "http://www.omg.org/spec/DD/20100524/DI"
    ns = {**NS, "bpmndi": bpmndi_ns, "omgdc": dc_ns, "omgdi": di_ns}

    for bpmn_file in (
        REPO_ROOT / "workflows" / "portfolio_monitor.bpmn20.xml",
        REPO_ROOT / "workflows" / "clearing_exception.bpmn20.xml",
    ):
        root = ET.fromstring(bpmn_file.read_text(encoding="utf-8"))
        proc = root.find("bpmn:process", ns)
        assert proc is not None, bpmn_file.name
        proc_id = proc.attrib["id"]

        plane = root.find("bpmndi:BPMNDiagram/bpmndi:BPMNPlane", ns)
        assert plane is not None, f"{bpmn_file.name} missing BPMNDiagram/BPMNPlane"
        assert plane.attrib.get("bpmnElement") == proc_id

        node_ids = {
            el.attrib["id"]
            for tag in (
                "bpmn:startEvent",
                "bpmn:serviceTask",
                "bpmn:userTask",
                "bpmn:exclusiveGateway",
                "bpmn:endEvent",
            )
            for el in proc.findall(tag, ns)
        }
        flow_ids = {el.attrib["id"] for el in proc.findall("bpmn:sequenceFlow", ns)}

        shapes = {
            sh.attrib["bpmnElement"]: sh for sh in plane.findall("bpmndi:BPMNShape", ns)
        }
        edges = {ed.attrib["bpmnElement"]: ed for ed in plane.findall("bpmndi:BPMNEdge", ns)}

        assert node_ids.issubset(shapes.keys()), f"{bpmn_file.name} missing BPMNShape for {node_ids - shapes.keys()}"
        assert flow_ids.issubset(edges.keys()), f"{bpmn_file.name} missing BPMNEdge for {flow_ids - edges.keys()}"

        for nid, sh in shapes.items():
            bounds = sh.find("omgdc:Bounds", ns)
            assert bounds is not None, f"{bpmn_file.name}:{nid} missing Bounds"
            assert float(bounds.attrib["width"]) > 0 and float(bounds.attrib["height"]) > 0

        for fid, ed in edges.items():
            wps = ed.findall("omgdi:waypoint", ns)
            assert len(wps) >= 2, f"{bpmn_file.name}:{fid} needs >= 2 waypoints"
