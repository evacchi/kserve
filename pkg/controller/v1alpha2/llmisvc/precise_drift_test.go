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
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
)

const (
	testServedName = "org/model"
	testKVEvents   = `{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv@$(POD_IP)@org/model"}`
	testEngine     = "vllm/vllm-openai:v0.34.0"
)

func enginePod(container corev1.Container) *corev1.PodSpec {
	container.Name = "main"
	return &corev1.PodSpec{Containers: []corev1.Container{container}}
}

func kvEventsEngine(args ...string) *corev1.PodSpec {
	return enginePod(corev1.Container{
		Image: testEngine,
		Args:  append([]string{"--kv-events-config", testKVEvents}, args...),
		Env: []corev1.EnvVar{{Name: "POD_IP", ValueFrom: &corev1.EnvVarSource{
			FieldRef: &corev1.ObjectFieldSelector{FieldPath: "status.podIP"},
		}}},
	})
}

func eppPlugins(plugins string) *v1alpha2.SchedulerConfigSpec {
	return &v1alpha2.SchedulerConfigSpec{Inline: &runtime.RawExtension{Raw: []byte("plugins:\n" + plugins)}}
}

// preciseService is a service whose engines, tokenizer and EPP agree.
func preciseService() *v1alpha2.LLMInferenceService {
	svc := &v1alpha2.LLMInferenceService{}
	svc.Name, svc.Namespace = "svc", "ns"
	svc.Spec.Model.Name = ptr.To(testServedName)
	svc.Spec.Template = kvEventsEngine()
	svc.Spec.Router = &v1alpha2.RouterSpec{Scheduler: &v1alpha2.SchedulerSpec{
		Config:    eppPlugins("- type: token-producer\n- type: precise-prefix-cache-producer\n"),
		Tokenizer: &v1alpha2.TokenizerSpec{Template: enginePod(corev1.Container{Image: "vllm/vllm-openai-cpu:v0.34.0"})},
	}}

	return svc
}

func TestPreciseRoutingMismatches(t *testing.T) {
	setEPP := func(params string) func(*v1alpha2.LLMInferenceService) {
		return func(svc *v1alpha2.LLMInferenceService) {
			svc.Spec.Router.Scheduler.Config = eppPlugins(
				"- type: token-producer\n- type: precise-prefix-cache-producer\n  parameters: " + params + "\n")
		}
	}
	tokenizer := func(svc *v1alpha2.LLMInferenceService) *corev1.Container {
		return &svc.Spec.Router.Scheduler.Tokenizer.Template.Containers[0]
	}

	tests := []struct {
		name string
		edit func(*v1alpha2.LLMInferenceService)
		want []string
	}{
		{name: "agreeing service", edit: func(*v1alpha2.LLMInferenceService) {}},

		// KV events
		{
			name: "engine publishes no events",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template = enginePod(corev1.Container{Image: testEngine})
			},
			want: []string{"spec.template publishes no KV events"},
		},
		{
			name: "events left disabled",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template.Containers[0].Args[1] = `{"endpoint":"tcp://*:5557","topic":"kv@ip@org/model"}`
			},
			want: []string{"spec.template publishes no KV events"},
		},
		{
			name: "prefill checked on its own",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Prefill = &v1alpha2.WorkloadSpec{Template: enginePod(corev1.Container{Image: testEngine})}
			},
			want: []string{"spec.prefill.template publishes no KV events"},
		},
		{
			// Pipeline-parallel workers run no engine core of their own.
			name: "worker without data parallelism",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Worker = enginePod(corev1.Container{Image: testEngine})
			},
		},
		{
			name: "data-parallel worker",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Parallelism = &v1alpha2.ParallelismSpec{Data: ptr.To(int32(2)), DataLocal: ptr.To(int32(1))}
				svc.Spec.Worker = enginePod(corev1.Container{Image: testEngine})
			},
			want: []string{"spec.worker publishes no KV events"},
		},
		{
			name: "args hidden behind envFrom",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template = enginePod(corev1.Container{Image: testEngine, EnvFrom: []corev1.EnvFromSource{{}}})
			},
		},
		{
			name: "port differs from the subscribed one",
			edit: setEPP("{kvEventsConfig: {podDiscoveryConfig: {socketPort: 6000}}}"),
			want: []string{"spec.template publishes KV events on port 5557, the scheduler subscribes to 6000"},
		},
		{
			name: "shared endpoint has no port to compare",
			edit: setEPP("{kvEventsConfig: {zmqEndpoint: 'tcp://*:6000', discoverPods: false}}"),
		},
		{
			name: "external event source has no port to compare",
			edit: setEPP("{kvEventsSourceRef: events}"),
		},
		{
			name: "topic names another model",
			edit: func(svc *v1alpha2.LLMInferenceService) { svc.Spec.Model.Name = ptr.To("renamed") },
			want: []string{`spec.template publishes KV events for model "org/model", requests use "renamed"`},
		},

		// Block size
		{
			name: "engine block is a multiple",
			edit: func(svc *v1alpha2.LLMInferenceService) { svc.Spec.Template = kvEventsEngine("--block-size", "128") },
		},
		{
			name: "engine block is a divisor",
			edit: func(svc *v1alpha2.LLMInferenceService) { svc.Spec.Template = kvEventsEngine("--block-size=8") },
		},
		{
			name: "engine block does not align",
			edit: func(svc *v1alpha2.LLMInferenceService) { svc.Spec.Template = kvEventsEngine("--block-size=24") },
			want: []string{"spec.template uses 24-token blocks, which do not align with the scheduler's 16"},
		},
		{
			name: "deprecated blockSize still counts",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				setEPP("{tokenProcessorConfig: {blockSize: 24}}")(svc)
				svc.Spec.Template = kvEventsEngine("--block-size=64")
			},
			want: []string{"spec.template uses 64-token blocks, which do not align with the scheduler's 24"},
		},

		// Rendering
		{
			name: "chat template only on the engine",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template = kvEventsEngine("--chat-template", "{{ messages }}")
			},
			want: []string{"--chat-template differs between spec.template and the tokenizer"},
		},
		{
			name: "chat template on both",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template = kvEventsEngine("--chat-template", "{{ messages }}")
				tokenizer(svc).Args = []string{"--chat_template={{ messages }}"}
			},
		},
		{
			name: "tokenizer mode only on the tokenizer",
			edit: func(svc *v1alpha2.LLMInferenceService) { tokenizer(svc).Args = []string{"--tokenizer-mode=slow"} },
			want: []string{"--tokenizer-mode differs between spec.template and the tokenizer"},
		},
		{
			// Each pod mounts the model at its own path.
			name: "tokenizer from the mounted model",
			edit: func(svc *v1alpha2.LLMInferenceService) { svc.Spec.Template = kvEventsEngine("--tokenizer=/mnt/models") },
		},
		{
			name: "chat template from the mounted model",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template = kvEventsEngine("--chat-template=/mnt/models/chat.jinja")
				tokenizer(svc).Args = []string{"--chat-template=/mnt/models/base/chat.jinja"}
			},
		},
		{
			name: "vLLM releases differ",
			edit: func(svc *v1alpha2.LLMInferenceService) { tokenizer(svc).Image = "vllm/vllm-openai-cpu:v0.31.0" },
			want: []string{"spec.template runs vLLM 0.34.0, the tokenizer 0.31.0"},
		},
		{
			name: "release of another engine is not compared",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				svc.Spec.Template.Containers[0].Image = "lmsysorg/sglang:v0.5.0"
			},
		},
		{
			name: "own tokenizer endpoint is not checked",
			edit: func(svc *v1alpha2.LLMInferenceService) {
				tokenizer(svc).Image = "vllm/vllm-openai-cpu:v0.31.0"
				svc.Spec.Router.Scheduler.Config = eppPlugins(
					"- type: token-producer\n  parameters: {vllm: {url: 'http://mine:8000'}}\n- type: precise-prefix-cache-producer\n")
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			svc := preciseService()
			tt.edit(svc)

			producer, ok := findPreciseProducer(svc.Spec)
			require.True(t, ok)
			assert.Equal(t, tt.want, preciseRoutingMismatches(svc, producer))
		})
	}
}

// Hand-written services pass vLLM flags in several shapes; a shape the check
// cannot read would be reported as drift on a working service.
func TestPreciseRoutingReadsLaunchForms(t *testing.T) {
	podIP := corev1.EnvVar{Name: "POD_IP", ValueFrom: &corev1.EnvVarSource{}}
	for name, engine := range map[string]corev1.Container{
		"equals form": {Args: []string{"--kv-events-config=" + testKVEvents}, Env: []corev1.EnvVar{podIP}},
		"underscores": {Args: []string{"--kv_events_config", testKVEvents}, Env: []corev1.EnvVar{podIP}},
		"kubelet reference": {
			Args: []string{"--kv-events-config", "$(KV)"},
			Env:  []corev1.EnvVar{podIP, {Name: "KV", Value: testKVEvents}},
		},
		"shell script with a variable": {
			Command: []string{"/bin/sh", "-c"},
			Args:    []string{"vllm serve /mnt/models \\\n  --kv-events-config \"$KV\" \\\n  --port 8000"},
			Env:     []corev1.EnvVar{podIP, {Name: "KV", Value: testKVEvents}},
		},
		"additional args": {
			Command: []string{"/bin/bash", "-c", `eval "exec vllm serve ${VLLM_ADDITIONAL_ARGS} \"\$@\""`, "--"},
			Env:     []corev1.EnvVar{podIP, {Name: "VLLM_ADDITIONAL_ARGS", Value: "--foo --kv-events-config '" + testKVEvents + "'"}},
		},
		"last one wins": {
			Args: []string{"--kv-events-config", `{"endpoint":"tcp://*:1"}`, "--kv-events-config", testKVEvents},
			Env:  []corev1.EnvVar{podIP},
		},
	} {
		t.Run(name, func(t *testing.T) {
			svc := preciseService()
			svc.Spec.Template = enginePod(engine)

			producer, ok := findPreciseProducer(svc.Spec)
			require.True(t, ok)
			assert.Empty(t, preciseRoutingMismatches(svc, producer))
		})
	}
}

func TestMarkPreciseRoutingParameters(t *testing.T) {
	svc := preciseService()
	markPreciseRoutingParameters(svc)
	condition := svc.Status.GetCondition(v1alpha2.PreciseRoutingParametersValid)
	require.NotNil(t, condition)
	assert.True(t, condition.IsTrue())

	svc.Spec.Template = enginePod(corev1.Container{Image: "vllm/vllm-openai:v0.31.0"})
	markPreciseRoutingParameters(svc)
	condition = svc.Status.GetCondition(v1alpha2.PreciseRoutingParametersValid)
	require.True(t, condition.IsFalse())
	assert.Equal(t, v1alpha2.ParameterMismatchReason, condition.Reason)
	assert.Equal(t, 1, strings.Count(condition.Message, "; "), condition.Message)
	assert.NotContains(t, GetFailConditions(svc), string(v1alpha2.PreciseRoutingParametersValid),
		"drift degrades routing, it does not make the service unready")

	for name, edit := range map[string]func(*v1alpha2.SchedulerSpec){
		"plugin removed": func(s *v1alpha2.SchedulerSpec) { s.Config = eppPlugins("- type: approx-prefix-cache-producer\n") },
		"external pool": func(s *v1alpha2.SchedulerSpec) {
			s.Pool = &v1alpha2.InferencePoolSpec{Ref: &corev1.LocalObjectReference{Name: "shared"}}
		},
	} {
		t.Run(name, func(t *testing.T) {
			svc := svc.DeepCopy()
			edit(svc.Spec.Router.Scheduler)
			markPreciseRoutingParameters(svc)
			assert.Nil(t, svc.Status.GetCondition(v1alpha2.PreciseRoutingParametersValid))
		})
	}
}

func TestVLLMRelease(t *testing.T) {
	for image, want := range map[string]string{
		"docker.io/vllm/vllm-openai-cpu:v0.31.0":       "0.31.0",
		"vllm/vllm-openai:0.31":                        "0.31",
		"vllm/vllm-openai:v0.31.0-cpu":                 "0.31.0",
		"registry.example.com:5000/vllm/openai:v0.1.0": "0.1.0",
		// No release to compare.
		"vllm/vllm-openai@sha256:" + strings.Repeat("a", 64): "",
		"vllm/vllm-openai:latest":                            "",
		"registry.example.com:5000/vllm/openai":              "",
		"lmsysorg/sglang:v0.5.0":                             "",
		"":                                                   "",
	} {
		release, ok := vllmRelease(image)
		assert.Equal(t, want, release, image)
		assert.Equal(t, want != "", ok, image)
	}
}
