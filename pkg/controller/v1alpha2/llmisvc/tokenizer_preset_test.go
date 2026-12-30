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
	"os"
	"path/filepath"
	"regexp"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The tokenizer renders prompts for the engines: a release that tokenizes
// differently makes every precise prefix lookup miss without an error.
func TestTokenizerPresetMatchesEngineRelease(t *testing.T) {
	presetDir := filepath.Join("..", "..", "..", "..", "config", "llmisvcconfig")
	tokenizerPreset := filepath.Join(presetDir, "config-llm-tokenizer.yaml")
	vllmImage := regexp.MustCompile(`image:\s*\S*vllm/vllm-openai(?:-cpu)?:(\S+)`)

	releasesOf := func(path string) []string {
		raw, err := os.ReadFile(filepath.Clean(path))
		require.NoError(t, err)

		matches := vllmImage.FindAllStringSubmatch(string(raw), -1)
		releases := make([]string, 0, len(matches))
		for _, match := range matches {
			releases = append(releases, match[1])
		}
		return releases
	}

	tokenizer := releasesOf(tokenizerPreset)
	require.Len(t, tokenizer, 1)

	presets, err := filepath.Glob(filepath.Join(presetDir, "config-llm-*.yaml"))
	require.NoError(t, err)

	engines := 0
	for _, preset := range presets {
		if preset == tokenizerPreset {
			continue
		}
		for _, release := range releasesOf(preset) {
			engines++
			assert.Equal(t, tokenizer[0], release, "%s and the tokenizer preset ship different vLLM releases", filepath.Base(preset))
		}
	}
	assert.NotZero(t, engines, "no engine preset found")
}
