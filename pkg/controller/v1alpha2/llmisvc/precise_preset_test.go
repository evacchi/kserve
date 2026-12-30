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

package llmisvc_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/yaml"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/controller/v1alpha2/llmisvc"
	kservetesting "github.com/kserve/kserve/pkg/testing"
)

const testPodIP = "10.0.0.7"

type eppConfig struct {
	Plugins []struct {
		Type       string `json:"type"`
		Parameters struct {
			KVEventsConfig struct {
				TopicFilter        string `json:"topicFilter"`
				DiscoverPods       bool   `json:"discoverPods"`
				PodDiscoveryConfig struct {
					SocketPort int `json:"socketPort"`
				} `json:"podDiscoveryConfig"`
			} `json:"kvEventsConfig"`
			PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName"`
		} `json:"parameters"`
	} `json:"plugins"`
	SchedulingProfiles []struct {
		Name    string `json:"name"`
		Plugins []struct {
			PluginRef string `json:"pluginRef"`
		} `json:"plugins"`
	} `json:"schedulingProfiles"`
}

func loadPreset(t *testing.T, filename string) *v1alpha2.LLMInferenceServiceConfig {
	t.Helper()
	path := filepath.Join(kservetesting.ProjectRoot(), "config", "llmisvcconfig", filename)
	data, err := os.ReadFile(filepath.Clean(path))
	require.NoError(t, err)

	return loadConfig(t, data, path)
}

// renderPresets merges presets in the order the controller applies them.
func renderPresets(t *testing.T, filenames ...string) *v1alpha2.LLMInferenceServiceConfig {
	t.Helper()
	specs := make([]v1alpha2.LLMInferenceServiceSpec, 0, len(filenames))
	for _, filename := range filenames {
		specs = append(specs, loadPreset(t, filename).Spec)
	}
	merged, err := llmisvc.MergeSpecs(t.Context(), specs...)
	require.NoError(t, err)

	rendered, err := llmisvc.ReplaceVariables(llmisvc.LLMInferenceServiceSample(),
		&v1alpha2.LLMInferenceServiceConfig{Spec: merged}, &llmisvc.Config{})
	require.NoError(t, err)

	return rendered
}

// expandPodIP does what the kubelet does to $(POD_IP): it resolves only
// variables declared earlier in the list.
func expandPodIP(t *testing.T, container *corev1.Container) {
	t.Helper()
	index := func(name string) int {
		return slices.IndexFunc(container.Env, func(e corev1.EnvVar) bool { return e.Name == name })
	}
	podIP, args := index("POD_IP"), index("VLLM_ADDITIONAL_ARGS")
	require.GreaterOrEqual(t, podIP, 0)
	require.Greater(t, args, podIP, "$(POD_IP) stays literal unless POD_IP comes first")

	container.Env[args].Value = strings.ReplaceAll(container.Env[args].Value, "$(POD_IP)", testPodIP)
}

// Engines publish and the EPP subscribes through settings in two components;
// a precise preset is useful only while they agree.
func TestPrecisePresetsAgreeOnKVEvents(t *testing.T) {
	run := vllmLaunchRunner(t)

	for _, tt := range []struct {
		name     string
		presets  []string
		engines  int
		profiles []string
	}{
		{
			name:     "single node",
			presets:  []string{"config-llm-template.yaml", "config-llm-precise-prefix-cache.yaml"},
			engines:  1,
			profiles: []string{"default"},
		},
		{
			name:     "prefill/decode",
			presets:  []string{"config-llm-prefill-template.yaml", "config-llm-decode-template.yaml", "config-llm-precise-prefix-cache-pd.yaml"},
			engines:  2,
			profiles: []string{"prefill", "decode"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rendered := renderPresets(t, tt.presets...)

			epp := eppConfig{}
			require.NoError(t, yaml.Unmarshal(rendered.Spec.Router.Scheduler.Config.Inline.Raw, &epp))

			const producer = "precise-prefix-cache-producer"
			types := make([]string, 0, len(epp.Plugins))
			socketPort := 0
			for _, plugin := range epp.Plugins {
				types = append(types, plugin.Type)
				switch plugin.Type {
				case producer:
					assert.True(t, plugin.Parameters.KVEventsConfig.DiscoverPods)
					assert.Equal(t, "kv@", plugin.Parameters.KVEventsConfig.TopicFilter)
					socketPort = plugin.Parameters.KVEventsConfig.PodDiscoveryConfig.SocketPort
				case "prefix-cache-scorer":
					assert.Equal(t, producer, plugin.Parameters.PrefixMatchInfoProducerName)
				}
			}
			assert.Subset(t, types, []string{"token-producer", producer, "prefix-cache-scorer"})

			profiles := make([]string, 0, len(epp.SchedulingProfiles))
			for _, profile := range epp.SchedulingProfiles {
				profiles = append(profiles, profile.Name)
				refs := make([]string, 0, len(profile.Plugins))
				for _, plugin := range profile.Plugins {
					refs = append(refs, plugin.PluginRef)
				}
				assert.Contains(t, refs, "prefix-cache-scorer", "profile %s ignores the precise index", profile.Name)
				assert.Subset(t, types, refs, "profile %s refers to undeclared plugins", profile.Name)
			}
			assert.ElementsMatch(t, tt.profiles, profiles)

			engines := vllmLaunchContainers(rendered)
			require.Len(t, engines, tt.engines)
			for role, container := range engines {
				expandPodIP(t, container)
				argv := run(t, container)

				flag := slices.Index(argv, "--kv-events-config")
				require.GreaterOrEqual(t, flag, 0, "%s publishes no KV events: %q", role, argv)
				events := struct {
					Enabled   bool   `json:"enable_kv_cache_events"`
					Publisher string `json:"publisher"`
					Endpoint  string `json:"endpoint"`
					Topic     string `json:"topic"`
				}{}
				require.NoError(t, json.Unmarshal([]byte(argv[flag+1]), &events), "%s: %s", role, argv[flag+1])

				served := argv[slices.Index(argv, "--served-model-name")+1]
				assert.True(t, events.Enabled)
				assert.Equal(t, "zmq", events.Publisher)
				assert.Equal(t, "kv@"+testPodIP+"@"+served, events.Topic, "the EPP keys blocks by the served name")
				_, port, _ := strings.Cut(events.Endpoint, "tcp://*:")
				assert.Equal(t, strconv.Itoa(socketPort), port, "%s publishes where the EPP does not subscribe", role)

				// A pinned size turns off vLLM's own choice, and the EPP adapts to any.
				assert.NotContains(t, argv, "--block-size")
			}
		})
	}
}
