# Copyright 2026 The KServe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time

import pytest
from kserve import KServeClient
from kubernetes import client

from ..common.http_retry import post_with_retry
from .fixtures import epp_metrics, inject_k8s_proxy, metric_samples
from .logging import logger
from .test_llm_inference_service import (
    KV_EVENTS_PROMPT,
    TestCase,
    completions_payload,
    create_llmisvc,
    get_llm_service_url,
    get_llmisvc,
    maybe_delete_llmisvc,
    publisher_model,
    wait_for,
    wait_for_llm_isvc_ready,
    wait_for_model_response,
)

PRECISE_PRESET = "kserve-config-llm-precise-prefix-cache"
PRECISE_PRODUCER = "precise-prefix-cache-producer"
MODEL_REWRITE_GROUP = "llm-d.ai"
MODEL_REWRITE_VERSION = "v1alpha2"
MODEL_REWRITE_PLURAL = "inferencemodelrewrites"

# Several of the CPU engine's 128-token blocks, so a repeat has blocks to hit.
PRECISE_PROMPT = KV_EVENTS_PROMPT * 2


@pytest.mark.parametrize(
    "test_case",
    [
        pytest.param(
            TestCase(
                base_refs=[
                    "router-managed",
                    "tokenizer-engine-release",
                    "scheduler-prometheus-scrape",
                    "workload-single-cpu",
                    "model-fb-opt-125m",
                ],
                prompt="KServe is a",
                service_name="precise-routing",
                payload_formatter=completions_payload,
            ),
            marks=[pytest.mark.cluster_cpu, pytest.mark.cluster_single_node],
            id="preset",
        ),
    ],
    indirect=True,
)
def test_precise_prefix_cache_routing(test_case: TestCase):
    """Precise routing fails quietly: requests keep succeeding while the EPP
    finds no cached prefix. A repeated prompt must hit the EPP's index, both
    under the served name and under the publisher alias the gateway advertises.
    """
    inject_k8s_proxy()
    kserve_client = KServeClient(
        config_file=os.environ.get("KUBECONFIG", "~/.kube/config"),
        client_configuration=client.Configuration(),
    )

    llm_isvc = test_case.llm_service
    name, namespace = llm_isvc.metadata.name, llm_isvc.metadata.namespace
    prefix = test_case.log_prefix
    test_failed = False
    # KServe ships this one, so the fixtures do not create it.
    llm_isvc.spec["baseRefs"].append({"name": PRECISE_PRESET})

    try:
        create_llmisvc(kserve_client, llm_isvc)
        wait_for_llm_isvc_ready(kserve_client, llm_isvc, test_case.wait_timeout)
        wait_for_model_response(kserve_client, test_case, test_case.wait_timeout)

        assert_parameters_agree(kserve_client, name, namespace)
        assert_publisher_alias_rewrite(namespace, name, test_case.model_name)

        core_api = client.CoreV1Api()
        url = get_llm_service_url(kserve_client, llm_isvc) + "/v1/completions"
        for model in (
            test_case.model_name,
            publisher_model(namespace, test_case.model_name),
        ):
            print(f"{prefix} Repeating a prompt under {model}")
            wait_for(
                lambda model=model: assert_repeat_hits(core_api, test_case, url, model),
                timeout=300,
                interval=5,
            )

    except Exception as e:
        test_failed = True
        logger.error(f"{prefix} Failed: {e}")
        raise
    finally:
        maybe_delete_llmisvc(kserve_client, llm_isvc, test_failed)


def assert_parameters_agree(kserve_client: KServeClient, name: str, namespace: str):
    status = get_llmisvc(kserve_client, name, namespace).get("status", {})
    conditions = {c["type"]: c for c in status.get("conditions", [])}
    condition = conditions.get("PreciseRoutingParametersValid")
    assert condition is not None, f"condition missing: {list(conditions)}"
    assert condition["status"] == "True", condition


def assert_publisher_alias_rewrite(namespace: str, name: str, model: str):
    """The EPP keys blocks by the request's target model, so the alias needs a
    rewrite to the served name to hit the index."""
    rewrites = client.CustomObjectsApi().list_namespaced_custom_object(
        MODEL_REWRITE_GROUP, MODEL_REWRITE_VERSION, namespace, MODEL_REWRITE_PLURAL
    )["items"]
    owned = [
        r
        for r in rewrites
        if any(o.get("name") == name for o in r["metadata"].get("ownerReferences", []))
    ]
    assert len(owned) == 1, f"want one InferenceModelRewrite owned by {name}: {owned}"
    rule = owned[0]["spec"]["rules"][0]
    assert rule["matches"][0]["model"]["value"] == publisher_model(namespace, model)
    assert rule["targets"][0]["modelRewrite"] == model


def assert_repeat_hits(
    core_api: client.CoreV1Api, test_case: TestCase, url: str, model: str
):
    """Sends a fresh prompt twice. The second must find cached tokens. Each try
    uses a new prefix: the engine publishes only blocks it has not cached."""
    namespace, name = test_case.namespace, test_case.llm_service.metadata.name
    payload = {
        "model": model,
        "prompt": f"{time.time_ns()} {PRECISE_PROMPT}",
        "max_tokens": 1,
    }

    post_with_retry(url, json_data=payload, timeout=test_case.response_timeout)
    before = precise_cached_tokens(core_api, namespace, name)
    resp = post_with_retry(url, json_data=payload, timeout=test_case.response_timeout)
    assert resp.status_code == 200, f"{model}: {resp.status_code} {resp.text}"
    hit = precise_cached_tokens(core_api, namespace, name) - before

    assert hit > 0, f"repeated prompt under {model} found no cached tokens"
    logger.info(f"repeated prompt under {model} found {hit:g} cached tokens")


def precise_cached_tokens(
    core_api: client.CoreV1Api, namespace: str, name: str
) -> float:
    metrics = epp_metrics(core_api, namespace, name)
    return sum(
        value
        for labels, value in metric_samples(
            metrics, "llm_d_epp_prefix_best_available_cached_tokens_sum"
        )
        if labels.get("plugin_name") == PRECISE_PRODUCER
    )
