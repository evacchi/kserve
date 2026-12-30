/*
Copyright 2026 The KServe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package llmisvc

import (
	"cmp"
	"encoding/json"
	"fmt"
	"net"
	"regexp"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/yaml"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/constants"
	"github.com/kserve/kserve/pkg/utils"
)

const (
	kvEventsConfigFlag = "--kv-events-config"
	blockSizeFlag      = "--block-size"

	// Defaults of llm-d-router's precise-prefix-cache-producer.
	defaultKVEventsSocketPort = 5557
	defaultEPPBlockSizeTokens = 16
)

// renderingFlags change how vLLM turns a request into tokens.
var renderingFlags = []string{"--tokenizer", "--tokenizer-mode", "--chat-template"}

// vllmReleaseTag matches the release at the head of a tag: v0.34.0, 0.34, 0.34.0-cpu.
var vllmReleaseTag = regexp.MustCompile(`^v?(\d+\.\d+(?:\.\d+)?)\b`)

// preciseProducer holds the EPP settings that engines and tokenizer must match.
type preciseProducer struct {
	TokenProcessorConfig struct {
		BlockSize       int `json:"blockSize"`
		BlockSizeTokens int `json:"blockSizeTokens"`
	} `json:"tokenProcessorConfig"`
	KVEventsConfig struct {
		ZMQEndpoint        string `json:"zmqEndpoint"`
		DiscoverPods       *bool  `json:"discoverPods"`
		PodDiscoveryConfig struct {
			SocketPort int `json:"socketPort"`
		} `json:"podDiscoveryConfig"`
	} `json:"kvEventsConfig"`
	KVEventsSourceRef string `json:"kvEventsSourceRef"`

	// ownTokenizer is set when the user points token-producer at their own endpoint.
	ownTokenizer bool
}

// findPreciseProducer returns the precise prefix cache settings of the EPP that
// KServe deploys for the service. Finding them is what "precise routing" means.
func findPreciseProducer(spec v1alpha2.LLMInferenceServiceSpec) (*preciseProducer, bool) {
	raw, ok := inlineSchedulerConfigBytes(spec)
	if !ok || spec.Router.Scheduler.Pool.HasRef() {
		return nil, false
	}

	config := struct {
		Plugins []struct {
			Type       string          `json:"type"`
			Parameters json.RawMessage `json:"parameters"`
		} `json:"plugins"`
	}{}
	if err := yaml.Unmarshal(raw, &config); err != nil {
		return nil, false
	}

	producer, found := &preciseProducer{}, false
	for _, plugin := range config.Plugins {
		switch plugin.Type {
		case precisePrefixCacheProducerPlugin, precisePrefixCacheScorerPlugin:
			found = true
			// The EPP reports parameters it cannot parse.
			if len(plugin.Parameters) > 0 && json.Unmarshal(plugin.Parameters, producer) != nil {
				return nil, false
			}
		case tokenProducerPlugin:
			params := struct {
				VLLM struct {
					URL string `json:"url"`
				} `json:"vllm"`
			}{}
			if len(plugin.Parameters) > 0 && json.Unmarshal(plugin.Parameters, &params) == nil {
				producer.ownTokenizer = params.VLLM.URL != ""
			}
		}
	}

	return producer, found
}

func (p *preciseProducer) blockSize() int {
	return cmp.Or(p.TokenProcessorConfig.BlockSizeTokens, p.TokenProcessorConfig.BlockSize, defaultEPPBlockSizeTokens)
}

// socketPort returns the port the EPP subscribes to on each pod, or false when
// it gets the events another way.
func (p *preciseProducer) socketPort() (int, bool) {
	events := p.KVEventsConfig
	if p.KVEventsSourceRef != "" || events.ZMQEndpoint != "" || (events.DiscoverPods != nil && !*events.DiscoverPods) {
		return 0, false
	}

	return cmp.Or(events.PodDiscoveryConfig.SocketPort, defaultKVEventsSocketPort), true
}

// markPreciseRoutingParameters reports whether engines, tokenizer and EPP agree.
// Requests are served either way, so a mismatch shows only in this condition.
func markPreciseRoutingParameters(llmSvc *v1alpha2.LLMInferenceService) {
	producer, ok := findPreciseProducer(llmSvc.Spec)
	if !ok {
		llmSvc.MarkPreciseRoutingParametersUnset()
		return
	}

	mismatches := preciseRoutingMismatches(llmSvc, producer)
	if len(mismatches) == 0 {
		llmSvc.MarkPreciseRoutingParametersValid()
		return
	}

	llmSvc.MarkPreciseRoutingParametersInvalid(v1alpha2.ParameterMismatchReason, "%s", strings.Join(mismatches, "; "))
}

type engine struct {
	field     string
	container *corev1.Container
}

// preciseEngines returns the containers that hold a KV cache, by spec field.
func preciseEngines(spec v1alpha2.LLMInferenceServiceSpec) []engine {
	var engines []engine
	add := func(field string, workload *v1alpha2.WorkloadSpec) {
		pods := []struct {
			field string
			spec  *corev1.PodSpec
		}{{field + ".template", workload.Template}}
		if workload.Parallelism.IsDataParallel() {
			// Other workers run no engine of their own.
			pods = append(pods, struct {
				field string
				spec  *corev1.PodSpec
			}{field + ".worker", workload.Worker})
		}

		for _, pod := range pods {
			if pod.spec == nil {
				continue
			}
			if c := utils.GetContainerWithName(pod.spec, constants.LLMInferenceServiceContainerName); c != nil {
				engines = append(engines, engine{field: pod.field, container: c})
			}
		}
	}

	add("spec", &spec.WorkloadSpec)
	if spec.Prefill != nil {
		add("spec.prefill", spec.Prefill)
	}

	return engines
}

func preciseRoutingMismatches(llmSvc *v1alpha2.LLMInferenceService, producer *preciseProducer) []string {
	tokenizer := managedTokenizer(llmSvc.Spec, producer)

	var mismatches []string
	for _, e := range preciseEngines(llmSvc.Spec) {
		mismatches = append(mismatches, kvEventsMismatches(e, producer, resolveModelName(llmSvc))...)
		mismatches = append(mismatches, blockSizeMismatches(e, producer)...)
		if tokenizer != nil {
			mismatches = append(mismatches, tokenizerMismatches(e, tokenizer)...)
		}
	}

	return mismatches
}

func managedTokenizer(spec v1alpha2.LLMInferenceServiceSpec, producer *preciseProducer) *corev1.Container {
	tokenizer := spec.Router.Scheduler.Tokenizer
	if producer.ownTokenizer || tokenizer == nil || tokenizer.Template == nil {
		return nil
	}

	return utils.GetContainerWithName(tokenizer.Template, tokenizerDeploymentContainerName)
}

func kvEventsMismatches(e engine, producer *preciseProducer, modelName string) []string {
	silent := []string{e.field + " publishes no KV events"}

	raw, state := vllmFlag(e.container, kvEventsConfigFlag)
	switch state {
	case flagUnknown:
		return nil
	case flagUnset:
		return silent
	case flagSet:
	}

	events := struct {
		Enabled  bool   `json:"enable_kv_cache_events"`
		Endpoint string `json:"endpoint"`
		Topic    string `json:"topic"`
	}{}
	if err := json.Unmarshal([]byte(raw), &events); err != nil {
		// vLLM does not start with it and says why.
		return nil
	}
	if !events.Enabled {
		return silent
	}

	var mismatches []string
	subscribed, perPod := producer.socketPort()
	published, ok := tcpPort(events.Endpoint)
	if perPod && ok && published != subscribed {
		mismatches = append(mismatches, fmt.Sprintf(
			"%s publishes KV events on port %d, the scheduler subscribes to %d", e.field, published, subscribed))
	}

	// The EPP keys blocks by the model in the topic: kv@<pod>@<model>.
	if model := topicModel(events.Topic); model != modelName {
		mismatches = append(mismatches, fmt.Sprintf(
			"%s publishes KV events for model %q, requests use %q", e.field, model, modelName))
	}

	return mismatches
}

// topicModel returns the model of a kv@<pod>@<model> topic, or of SGLang's kv@<model>.
func topicModel(topic string) string {
	parts := strings.SplitN(topic, "@", 3)
	return parts[len(parts)-1]
}

// tcpPort returns the port of a ZMQ endpoint such as tcp://*:5557.
func tcpPort(endpoint string) (int, bool) {
	address, found := strings.CutPrefix(endpoint, "tcp://")
	if !found {
		return 0, false
	}
	_, text, err := net.SplitHostPort(address)
	if err != nil {
		return 0, false
	}
	port, err := strconv.Atoi(text)

	return port, err == nil
}

// blockSizeMismatches reports a pinned engine block size that the EPP cannot
// convert to its own: one of the two must divide the other.
func blockSizeMismatches(e engine, producer *preciseProducer) []string {
	raw, state := vllmFlag(e.container, blockSizeFlag)
	size, err := strconv.Atoi(raw)
	if state != flagSet || err != nil || size <= 0 {
		return nil
	}

	scheduler := producer.blockSize()
	if size%scheduler == 0 || scheduler%size == 0 {
		return nil
	}

	return []string{fmt.Sprintf("%s uses %d-token blocks, which do not align with the scheduler's %d", e.field, size, scheduler)}
}

func tokenizerMismatches(e engine, tokenizer *corev1.Container) []string {
	var mismatches []string
	for _, flag := range renderingFlags {
		engineValue, engineState := vllmFlag(e.container, flag)
		tokenizerValue, tokenizerState := vllmFlag(tokenizer, flag)
		if engineState == flagUnknown || tokenizerState == flagUnknown {
			continue
		}
		if inModel(engineValue, constants.DefaultModelLocalMountPath) != inModel(tokenizerValue, tokenizerModelName) {
			mismatches = append(mismatches, fmt.Sprintf("%s differs between %s and the tokenizer", flag, e.field))
		}
	}

	engineRelease, engineOK := vllmRelease(e.container.Image)
	tokenizerRelease, tokenizerOK := vllmRelease(tokenizer.Image)
	if engineOK && tokenizerOK && engineRelease != tokenizerRelease {
		mismatches = append(mismatches, fmt.Sprintf("%s runs vLLM %s, the tokenizer %s", e.field, engineRelease, tokenizerRelease))
	}

	return mismatches
}

// inModel shortens a path inside the mounted model, which each pod mounts at
// its own path. The model itself, the default --tokenizer, becomes empty.
func inModel(value, mountPath string) string {
	return strings.TrimRight(strings.TrimPrefix(value, mountPath), "/")
}

// vllmRelease returns the release a vLLM image tag pins, or false when it names none.
func vllmRelease(image string) (string, bool) {
	// The tag follows the last colon of the last path element, so a registry
	// port (host:5000/repo) is not taken for one.
	name := image[strings.LastIndex(image, "/")+1:]
	_, tag, tagged := strings.Cut(name, ":")
	if !tagged || strings.Contains(name, "@") || !strings.Contains(image, "vllm") {
		return "", false
	}
	match := vllmReleaseTag.FindStringSubmatch(tag)
	if match == nil {
		return "", false
	}

	return match[1], true
}
